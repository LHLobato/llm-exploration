from peft import PeftModel
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Dataset
import pandas as pd
import numpy as np
import timm
import os
from tqdm import tqdm
import joblib
from pathlib import Path
from PIL import Image
from torchvision import transforms
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import BitsAndBytesConfig
from datetime import datetime
from MLP import MultiLayerPerceptron

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


def tprint(*args, **kwargs):
    """Print com timestamp automático."""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"{timestamp} |", *args, **kwargs)


from huggingface_hub import login

_hf_token = os.environ.get("HF_TOKEN")
if _hf_token:
    login(token=_hf_token)


SYSTEM_INSTRUCTION = (
    "You are a cybersecurity classifier. "
    "Analyze the domain record below and classify it as benign or malicious. "
    "Use 0 for benign and 1 for malicious"
)

COLS_TO_DROP = ["malicious", "name", "prompt", "image_path", "label"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


LLM_TYPES = ("llama", "bert")
TAB_TYPES = ("xgboost", "mlp")
DEFAULT_LLAMA_BASE = "meta-llama/Llama-3.2-1B-Instruct"
# Mesmo max_length usado no treino (training/bert_training.py -> preprocess_function).
DEFAULT_TEXT_MAX_LEN = 200
DEFAULT_MLP_ARCH = [42, 256, 128, 64, 2]


def make_loader(ds: TensorDataset, batch_size: int = 64, shuffle: bool = False) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=4, pin_memory=torch.cuda.is_available())


def prepare_dataset(df: pd.DataFrame, n_samples: int | None = None,
                    random_state: int = 42, feature_cols: list | None = None) -> TensorDataset:
    if n_samples is not None and n_samples < len(df):
        df = (
            df.groupby('malicious', group_keys=False)
              .apply(lambda g: g.sample(
                  min(len(g), round(n_samples * len(g) / len(df))),
                  random_state=random_state))
        )
    if feature_cols is not None:
        x_df = df[feature_cols]
    else:
        x_df = df.drop(columns=COLS_TO_DROP, errors='ignore').select_dtypes(include=['number'])
    if x_df.isnull().any().any():
        x_df = x_df.fillna(0.0)
    X = torch.tensor(x_df.values, dtype=torch.float32)
    label_col = 'malicious' if 'malicious' in df.columns else 'label'
    y = (
        torch.tensor(df[label_col].values, dtype=torch.long)
        if label_col in df.columns
        else torch.zeros(len(df), dtype=torch.long)
    )
    return TensorDataset(X, y)


class TextInferenceDataset(Dataset):
    """
    Formata os prompts exatamente como no treino (training/bert_training.py):
        - Llama (CHAT_TEMPLATE_MODELS): chat template com SYSTEM_INSTRUCTION no turno do usuário
        - BERT/encoders: texto puro "{SYSTEM_INSTRUCTION}\\n\\n{prompt}", sem chat template
    """
    def __init__(self, texts, tokenizer, max_len=DEFAULT_TEXT_MAX_LEN, use_chat_template=True):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.use_chat_template = use_chat_template

    def _format(self, text) -> str:
        content = f"{SYSTEM_INSTRUCTION}\n\n{str(text)}"
        if not self.use_chat_template:
            return content
        messages = [{"role": "user", "content": content}]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self._format(self.texts[idx])


class ImagePathDataset(Dataset):
    """Dataset que carrega imagens GADF do disco sob demanda, redimensionando para 224x224 com normalização ImageNet."""
    def __init__(self, image_paths, img_size=224, transform=None):
        self.image_paths = image_paths
        self.transform = transform or transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        return self.transform(img)


class Domain_Ensemble:
    def __init__(
        self,
        cnn_path,
        tab_path,
        llm_path,
        vision_model_name='fastvit_t8',
        img_size=224,
        device='cuda',
        vision_pos_idx=0,
        quantize_llm=True,
        llm_type='llama',
        llm_base_model=None,
        text_max_len=DEFAULT_TEXT_MAX_LEN,
        tab_type='xgboost',
        mlp_arch=None,
        tab_feature_cols=None,
    ):
        """
        vision_pos_idx: índice da classe "malicious" na saída do modelo de visão.
            Se o treino usou ImageFolder com as pastas {malicious, normal}, a ordem
            alfabética resulta em malicious=0 e normal=1, portanto o padrão é 0.
            Se o modelo de visão foi treinado com malicious=1, use 1.
        quantize_llm: carrega o Llama em NF4 (4 bits), como no treino com QLoRA.
            Requer GPU CUDA; em CPU, o carregamento ocorre sem quantização.
            Ignorado para BERT (treinado em precisão cheia).
        llm_type: 'llama' (Llama 3.2 + adapter DoRA/LoRA) ou 'bert'
            (BERT-Base / distilBERT / DEBERTa / ModernBERT).
        llm_base_model: modelo base sobre o qual o adapter PEFT é aplicado. Se None,
            usa `base_model_name_or_path` do adapter_config.json (ou Llama-3.2-1B-Instruct).
            Só é usado quando `llm_path` contém um adapter PEFT (adapter_config.json).
        text_max_len: max_length da tokenização (treino usou 200).
        tab_type: 'xgboost' (modelo .joblib do XGBClassifier) ou 'mlp'
            (checkpoint PyTorch .pt/.pth da MultiLayerPerceptron em MLP.py).
        mlp_arch: lista com a arquitetura da MLP (padrão: [42, 256, 128, 64, 2]).
        """
        llm_type = llm_type.lower()
        if llm_type not in LLM_TYPES:
            raise ValueError(f"llm_type inválido: '{llm_type}'. Use um de {LLM_TYPES}.")

        tab_type = tab_type.lower()
        if tab_type == "xgb":
            tab_type = "xgboost"
        if tab_type not in TAB_TYPES:
            raise ValueError(f"tab_type inválido: '{tab_type}'. Use um de {TAB_TYPES}.")

        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.vision_model_name = vision_model_name
        self.img_size = img_size
        self.vision_pos_idx = int(vision_pos_idx)
        self.llm_type = llm_type
        self.tab_type = tab_type
        self.mlp_arch = list(mlp_arch) if mlp_arch is not None else list(DEFAULT_MLP_ARCH)
        self.tab_feature_cols = list(tab_feature_cols) if tab_feature_cols is not None else None
        self.text_max_len = int(text_max_len)
        # bf16 para o texto: coincide com bnb_4bit_compute_dtype do treino e evita
        # overflow (NaN) que o fp16 (padrão do autocast) pode causar no Llama.
        self._text_amp_dtype = (
            torch.bfloat16
            if self.device.type == 'cuda' and torch.cuda.is_bf16_supported()
            else torch.float16
        )

        tprint(f"[LOAD] Vision Model ({vision_model_name} - GADF) | classe positiva = índice {self.vision_pos_idx}...")
        self.vision_model = timm.create_model(
            vision_model_name,
            pretrained=False,
            num_classes=2,
        )
        try:
            checkpoint = torch.load(cnn_path, map_location=self.device, weights_only=False)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict_to_load = checkpoint['model_state_dict']
            elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                state_dict_to_load = checkpoint['state_dict']
            else:
                state_dict_to_load = checkpoint

            self.vision_model.load_state_dict(state_dict_to_load)
        except Exception as e:
            raise RuntimeError(f"Erro ao carregar o checkpoint do FastViT ({cnn_path}): {e}")

        self.vision_model.to(self.device)
        self.vision_model.eval()

        self._load_text_model(llm_path, llm_base_model, quantize_llm)
        self._load_tabular_model(tab_path)

        self.clf = LogisticRegression(random_state=42, max_iter=1000)
        self.clf_logits = LogisticRegression(random_state=42, max_iter=1000)
        self.best_threshold_logits = 0.5
        self.meta_model = self.clf
        tprint("[LOAD] Individual Models Loaded...")

    @property
    def text_model_label(self) -> str:
        return "Llama 3.2" if self.llm_type == "llama" else "BERT-Base"

    @property
    def tab_model_label(self) -> str:
        return "XGBoost" if self.tab_type == "xgboost" else "MLP"

    def _load_tabular_model(self, tab_path):
        """
        Carrega o modelo tabular conforme `self.tab_type`:
            - 'xgboost': carrega o classificador salvo via joblib (.joblib)
            - 'mlp': instancia MultiLayerPerceptron (de MLP.py / mlp-test) e carrega o state_dict (.pt/.pth)
        """
        if self.tab_type == "xgboost":
            tprint("[LOAD] Tabular model (XGBoost via joblib)...")
            try:
                self.tab_model = joblib.load(tab_path)
            except Exception as e:
                raise RuntimeError(f"Erro ao carregar o modelo tabular XGBoost via joblib ({tab_path}): {e}")
        else:
            tprint(f"[LOAD] Tabular model (MLP {self.mlp_arch} via PyTorch)...")
            runs = {
                'model_type':     'MLP',
                'architecture':   self.mlp_arch,
                'activation':     nn.ReLU,
                'regularization': 0.0,
                'model_kwargs':   {},
            }
            self.tab_model = MultiLayerPerceptron(
                runs['architecture'],
                runs['regularization'],
                runs['activation'],
            ).to(self.device)

            try:
                checkpoint = torch.load(tab_path, map_location=self.device, weights_only=True)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    state_dict_to_load = checkpoint['model_state_dict']
                elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                    state_dict_to_load = checkpoint['state_dict']
                else:
                    state_dict_to_load = checkpoint

                self.tab_model.load_state_dict(state_dict_to_load)
            except Exception as e:
                raise RuntimeError(f"Erro ao carregar o checkpoint da MLP ({tab_path}): {e}")

            # Importante: a MLP possui BatchNorm1d nas camadas ocultas; precisa estar em .eval() na inferência.
            self.tab_model.eval()

    def _load_text_model(self, llm_path, llm_base_model, quantize_llm):
        """
        Carrega o modelo de texto (Llama 3.2 ou BERT) reproduzindo a configuração do treino:
            - Se `llm_path` contém adapter_config.json -> carrega a base + adapter PEFT (DoRA/LoRA).
            - Caso contrário -> `llm_path` é um checkpoint completo (fine-tuning cheio ou adapter mergeado).
        """
        llm_dir = Path(llm_path).expanduser()
        adapter_cfg_path = llm_dir / "adapter_config.json"
        is_adapter = adapter_cfg_path.is_file()

        id2label = {0: "Benign", 1: "Malicious"}
        label2id = {"Benign": 0, "Malicious": 1}
        load_kwargs = {"num_labels": 2, "id2label": id2label, "label2id": label2id}

        # Quantização NF4 apenas para o Llama (no treino, BERTs não foram quantizados).
        use_quant = self.llm_type == "llama" and quantize_llm and self.device.type == 'cuda'
        if use_quant:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            load_kwargs["device_map"] = {"": self.device.index or 0}

        if is_adapter:
            base_path = llm_base_model
            if base_path is None:
                import json
                base_path = json.loads(adapter_cfg_path.read_text()).get("base_model_name_or_path")
            if base_path is None:
                if self.llm_type != "llama":
                    raise ValueError(
                        f"{llm_dir} é um adapter PEFT, mas o modelo base não foi encontrado. "
                        "Informe --llm_base_model."
                    )
                base_path = DEFAULT_LLAMA_BASE
        else:
            base_path = str(llm_dir)

        tprint(
            f"[LOAD] Text model ({self.text_model_label}) | base={base_path} | "
            f"adapter={'sim' if is_adapter else 'não'} | NF4={'sim' if use_quant else 'não'} | "
            f"max_len={self.text_max_len}"
        )

        self.llm_model = AutoModelForSequenceClassification.from_pretrained(base_path, **load_kwargs)
        if is_adapter:
            self.llm_model = PeftModel.from_pretrained(self.llm_model, str(llm_dir))

        # Modelos bitsandbytes já estão na GPU via device_map; .to() não é suportado neles.
        if not use_quant:
            self.llm_model.to(self.device)
        self.llm_model.eval()

        # O tokenizer salvo junto do checkpoint/adapter é o mesmo usado no treino.
        self.llm_tokenizer = AutoTokenizer.from_pretrained(str(llm_dir), local_files_only=True)

        if self.llm_type == "llama":
            # Igual ao treino: pad = eos (se ausente) e left padding.
            if self.llm_tokenizer.pad_token is None:
                self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token
                self.llm_tokenizer.pad_token_id = self.llm_tokenizer.eos_token_id
            self.llm_tokenizer.padding_side = "left"
            self._use_chat_template = True
        else:
            # Encoders: padding padrão do tokenizer (à direita) e sem chat template.
            self._use_chat_template = False

        self.llm_model.config.pad_token_id = self.llm_tokenizer.pad_token_id
        if self.llm_type == "bert" and "deberta" in str(getattr(self.llm_model.config, "model_type", "")).lower():
            self.llm_model.config.bos_token_id = self.llm_tokenizer.bos_token_id
            self.llm_model.config.eos_token_id = self.llm_tokenizer.eos_token_id

    @staticmethod
    def _sanitize_probs(name, arr):
        """Substitui NaN/Inf por 0.5 (neutro) e avisa — antes eram silenciosamente viradas em 0 (benigno)."""
        bad = ~np.isfinite(arr)
        n_bad = int(bad.sum())
        if n_bad:
            tprint(
                f"[ALERTA] {name}: {n_bad} probabilidades NaN/Inf ({n_bad / arr.size:.2%}). "
                "Substituídas por 0.5. Verifique overflow de precisão (fp16) ou entradas inválidas."
            )
            arr = np.where(bad, 0.5, arr)
        return arr

    def _prepare_tabular_features(self, X_tabular):
        """
        Prepara o DataFrame/array de entrada tabular exatamente como no treino do
        XGBClassifier (drop de colunas não tabulares, seleção numérica,
        fillna(0.0) e alinhamento com feature_names_in_ / booster.feature_names).
        """
        if isinstance(X_tabular, pd.DataFrame):
            drop_cols = [c for c in COLS_TO_DROP if c in X_tabular.columns]
            x_df = X_tabular.drop(columns=drop_cols, errors="ignore")
            x_df = x_df.select_dtypes(include=["number"]).copy()

            if x_df.isnull().any().any():
                x_df = x_df.fillna(0.0)

            expected_cols = getattr(self.tab_model, "feature_names_in_", None)
            if expected_cols is None and hasattr(self.tab_model, "get_booster"):
                try:
                    expected_cols = self.tab_model.get_booster().feature_names
                except Exception:
                    expected_cols = None

            if expected_cols is not None:
                expected_cols = list(expected_cols)
                missing = [c for c in expected_cols if c not in x_df.columns]
                if missing:
                    raise ValueError(
                        f"Colunas esperadas pelo modelo tabular ausentes no DataFrame: {missing}"
                    )
                x_df = x_df[expected_cols]
            else:
                n_expected = getattr(self.tab_model, "n_features_in_", None)
                if n_expected is not None and x_df.shape[1] != n_expected:
                    raise ValueError(
                        f"O modelo tabular espera {n_expected} features, mas o DataFrame tem "
                        f"{x_df.shape[1]} colunas numéricas (sem nomes salvos no modelo para alinhar)."
                    )
                tprint(
                    "[ALERTA] Modelo tabular sem nomes de features salvos: a ORDEM das colunas "
                    "não pode ser validada e precisa ser idêntica à do treino."
                )

            return x_df

        if isinstance(X_tabular, torch.Tensor):
            X_tabular = X_tabular.detach().cpu().numpy()

        if isinstance(X_tabular, np.ndarray):
            return np.nan_to_num(X_tabular, nan=0.0)

        raise TypeError(f"X_tabular inválido: {type(X_tabular)}")

    def _resolve_image_loader(self, X_image, batch_size):
        if isinstance(X_image, (np.ndarray, torch.Tensor)):
            tensor = torch.tensor(X_image, dtype=torch.float32) if isinstance(X_image, np.ndarray) else X_image.float()
            return DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=False), None

        if isinstance(X_image, (str, Path)):
            root = Path(X_image).expanduser()
            EXTENSIONS = {'.png', '.jpg', '.jpeg'}

            # se tiver subpastas (malicious/normal/benign), coleta por pasta ordenado
            subfolders = sorted([p for p in root.iterdir() if p.is_dir()])

            if subfolders:
                paths, labels = [], []
                # mapeia nome da pasta → label
                label_map = {'malicious': 1, 'normal': 0, 'benign': 0}
                for folder in subfolders:
                    folder_label = label_map.get(folder.name.lower(), -1)
                    folder_files = sorted([
                        p for p in folder.iterdir()
                        if p.is_file() and p.suffix.lower() in EXTENSIONS
                    ])
                    paths.extend(folder_files)
                    labels.extend([folder_label] * len(folder_files))
            else:
                # diretório plano, sem subpastas
                paths = sorted([p for p in root.iterdir() if p.suffix.lower() in EXTENSIONS])
                labels = None

            X_image = paths
            self._image_labels_from_dir = np.array(labels) if labels else None

        # lista de paths
        if isinstance(X_image, list) and len(X_image) > 0 and isinstance(X_image[0], (str, Path)):
            dataset = ImagePathDataset([Path(p) for p in X_image], img_size=self.img_size)
            return DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=4,
                pin_memory=self.device.type == 'cuda'
            ), X_image  # retorna também os paths resolvidos

        raise TypeError(f"X_image inválido: {type(X_image)}")

    def _get_base_predictions(self, X_image, X_tabular, X_text_raw, batch_size=32):
        """Gera as probabilidades da classe positiva (malicious=1) para os 3 modelos base."""

        tprint(f"[VISION] Predicting with {self.vision_model_name}...")
        image_loader, _ = self._resolve_image_loader(X_image, batch_size)

        all_preds_vision = []
        with torch.no_grad():
            for batch in tqdm(image_loader, desc=f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | [VISION Predict]"):
                image_batch = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(self.device)
                with torch.amp.autocast('cuda', enabled=self.device.type == 'cuda'):
                    outputs = self.vision_model(image_batch)
                    logits = outputs.logits if hasattr(outputs, 'logits') else outputs
                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
                all_preds_vision.append(probs)

        # Usa o índice configurado da classe "malicious" no modelo de visão.
        preds_vision = np.concatenate(all_preds_vision, axis=0)[:, self.vision_pos_idx].reshape(-1, 1)
        preds_vision = self._sanitize_probs("VISION", preds_vision)

        tprint(f"[TEXT] Predicting with {self.text_model_label}...")
        text_dataset = TextInferenceDataset(
            X_text_raw,
            self.llm_tokenizer,
            max_len=self.text_max_len,
            use_chat_template=self._use_chat_template,
        )

        def _collate(batch_texts):
            enc = self.llm_tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=text_dataset.max_len,
                return_tensors='pt',
            )
            return {'input_ids': enc['input_ids'], 'attention_mask': enc['attention_mask']}

        text_loader = DataLoader(text_dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate)
        all_preds_llm = []
        n_truncated = 0
        with torch.no_grad():
            for batch in tqdm(text_loader, desc=f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | [TEXT Predict]"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                n_truncated += int((attention_mask.sum(dim=1) >= text_dataset.max_len).sum().item())
                with torch.amp.autocast('cuda', dtype=self._text_amp_dtype, enabled=self.device.type == 'cuda'):
                    outputs = self.llm_model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(outputs.logits.float(), dim=-1).detach().cpu().numpy()
                all_preds_llm.append(probs)

        if n_truncated:
            tprint(
                f"[INFO] TEXT: {n_truncated}/{len(text_dataset)} prompts atingiram max_length="
                f"{text_dataset.max_len} e foram truncados (o treino usou o mesmo limite)."
            )

        preds_llm = np.concatenate(all_preds_llm, axis=0)[:, 1].reshape(-1, 1)
        preds_llm = self._sanitize_probs("TEXT", preds_llm)

        tprint(f"[TABULAR] Predicting with {self.tab_model_label}...")
        if self.tab_type == "xgboost":
            x_tab_prepared = self._prepare_tabular_features(X_tabular)
            preds_tab = self.tab_model.predict_proba(x_tab_prepared)[:, 1].reshape(-1, 1)
        else:
            if isinstance(X_tabular, pd.DataFrame):
                feat_ds = prepare_dataset(X_tabular, len(X_tabular), feature_cols=self.tab_feature_cols)
            elif isinstance(X_tabular, (np.ndarray, torch.Tensor)):
                tensor_x = (
                    torch.tensor(np.nan_to_num(X_tabular, nan=0.0), dtype=torch.float32)
                    if isinstance(X_tabular, np.ndarray)
                    else X_tabular.float()
                )
                feat_ds = TensorDataset(tensor_x, torch.zeros(len(tensor_x), dtype=torch.long))
            else:
                raise TypeError(f"X_tabular inválido para MLP: {type(X_tabular)}")

            feat_loader = make_loader(feat_ds, batch_size=batch_size, shuffle=False)
            all_preds_tab = []
            with torch.no_grad():
                for batch in tqdm(feat_loader, desc=f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | [TABULAR Predict]"):
                    outputs = self.tab_model(batch[0].to(self.device))
                    probs = torch.softmax(outputs.float(), dim=-1).detach().cpu().numpy()
                    all_preds_tab.append(probs)
            preds_tab = np.concatenate(all_preds_tab, axis=0)[:, 1].reshape(-1, 1)

        preds_tab = self._sanitize_probs("TABULAR", preds_tab)

        return preds_vision, preds_llm, preds_tab

    @staticmethod
    def _to_logits(probs, eps=1e-6):
        """Converte probabilidades p ∈ (0, 1) em log-odds (logits): log(p / (1 - p))."""
        p = np.clip(probs, eps, 1.0 - eps)
        return np.log(p / (1.0 - p))

    def fit(self, X_image, X_val_tabular, X_val_text_raw, y_val, base_preds=None):
        """
        Treina o meta-modelo de Stacking (LogisticRegression) usando previsões do conjunto de validação,
        tanto sobre probabilidades quanto sobre log-odds (logits).

        X_image pode ser:
            - np.ndarray / Tensor com imagens já carregadas
            - list de paths para imagens
            - str / Path de diretório raiz
        """
        if base_preds is None:
            tprint("[TRAIN] Collecting predictions from validation set...")
            p_vision, p_llm, p_tabular = self._get_base_predictions(X_image, X_val_tabular, X_val_text_raw)
        else:
            p_vision, p_llm, p_tabular = base_preds

        X_meta_train = np.hstack((p_vision, p_llm, p_tabular))
        X_meta_logits = self._to_logits(X_meta_train)

        tprint("[TRAIN] Training Stacking meta-model (Probabilities & Logits)...")
        self.clf.fit(X_meta_train, y_val)
        self.clf_logits.fit(X_meta_logits, y_val)

        # Encontra o limiar que maximiza a acurácia no conjunto de validação para o Stacking em logits
        val_probs_logits = self.clf_logits.predict_proba(X_meta_logits)[:, 1]
        thresholds = np.linspace(0.20, 0.80, 121)
        best_acc = -1.0
        best_thr = 0.5
        for thr in thresholds:
            acc = float(np.mean((val_probs_logits >= thr).astype(int) == y_val))
            if acc > best_acc:
                best_acc = acc
                best_thr = float(thr)
        self.best_threshold_logits = best_thr
        tprint(f"[TRAIN] Meta-model training finished! (Best val threshold on logits = {self.best_threshold_logits:.3f})")
        return p_vision, p_llm, p_tabular

    def save_meta(self, path):
        """Salva o meta-modelo de stacking (LogisticRegression) junto com metadados."""
        if not hasattr(self.clf, 'classes_'):
            raise RuntimeError("Meta-modelo não treinado. Chame .fit() antes de salvar.")
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.clf,
                "model_logits": self.clf_logits,
                "best_threshold_logits": self.best_threshold_logits,
                "feature_order": ["vision", "llm", "tabular"],
                "vision_pos_idx": self.vision_pos_idx,
                "llm_type": self.llm_type,
                "tab_type": self.tab_type,
            },
            path,
        )
        tprint(f"[SAVE] Meta-modelo salvo em {path}")

        # Versão portátil (sem depender da versão do scikit-learn): a regressão
        # logística é p(malicious) = sigmoid(coef · [p_vision, p_llm, p_tabular] + intercept)
        import json
        json_path = path.with_suffix(".json")
        json_path.write_text(
            json.dumps(
                {
                    "feature_order": ["vision", "llm", "tabular"],
                    "coef": [float(c) for c in self.clf.coef_[0]],
                    "intercept": float(self.clf.intercept_[0]),
                    "vision_pos_idx": self.vision_pos_idx,
                    "llm_type": self.llm_type,
                    "tab_type": self.tab_type,
                    "threshold": 0.5,
                },
                indent=2,
            )
        )
        tprint(f"[SAVE] Meta-modelo (JSON portátil) salvo em {json_path}")

    def load_meta(self, path):
        """Carrega um meta-modelo salvo com save_meta()."""
        path = Path(path).expanduser()
        data = joblib.load(path)
        if data.get("vision_pos_idx") != self.vision_pos_idx:
            tprint(
                f"[ALERTA] vision_pos_idx do meta-modelo salvo ({data.get('vision_pos_idx')}) "
                f"difere do atual ({self.vision_pos_idx})."
            )
        saved_llm_type = data.get("llm_type")
        if saved_llm_type is not None and saved_llm_type != self.llm_type:
            raise ValueError(
                f"O meta-modelo em {path} foi treinado com llm_type='{saved_llm_type}', "
                f"mas o ensemble atual usa '{self.llm_type}'. Os coeficientes não são intercambiáveis."
            )
        saved_tab_type = data.get("tab_type")
        if saved_tab_type is not None and saved_tab_type != self.tab_type:
            raise ValueError(
                f"O meta-modelo em {path} foi treinado com tab_type='{saved_tab_type}', "
                f"mas o ensemble atual usa '{self.tab_type}'. Os coeficientes não são intercambiáveis."
            )
        self.clf = data["model"]
        self.clf_logits = data.get("model_logits", self.clf)
        self.best_threshold_logits = float(data.get("best_threshold_logits", 0.5))
        self.meta_model = self.clf
        tprint(f"[LOAD] Meta-modelo carregado de {path}")

    def predict_proba(self, X_image=None, X_tabular=None, X_text_raw=None, method='stacking', weights=None, base_preds=None):
        """
        Gera probabilidades finais `(N, 2)` do ensemble para a estratégia escolhida:
            - 'stacking': usa o meta-modelo LogisticRegression treinado nas probabilidades
            - 'stacking_logits': usa o meta-modelo LogisticRegression treinado nos log-odds (logits)
            - 'soft_voting' (ou 'voting'): média (simples ou ponderada) das probabilidades dos 3 modelos
            - 'hard_voting': proporção de votos majoritários entre os 3 modelos base
        """
        if base_preds is None:
            p_vision, p_llm, p_tabular = self._get_base_predictions(X_image, X_tabular, X_text_raw)
        else:
            p_vision, p_llm, p_tabular = base_preds

        X_meta = np.hstack((p_vision, p_llm, p_tabular))
        method_key = method.lower()

        if method_key == 'stacking':
            if not hasattr(self.clf, 'classes_'):
                raise RuntimeError("Meta-modelo não treinado. Chame .fit() primeiro.")
            return self.clf.predict_proba(X_meta)

        if method_key in ('stacking_logits', 'logits'):
            if not hasattr(self.clf_logits, 'classes_'):
                raise RuntimeError("Meta-modelo (logits) não treinado. Chame .fit() primeiro.")
            return self.clf_logits.predict_proba(self._to_logits(X_meta))

        if method_key in ('soft_voting', 'voting', 'soft'):
            prob_pos = np.average(X_meta, axis=1, weights=weights)
            return np.column_stack((1.0 - prob_pos, prob_pos))

        if method_key in ('hard_voting', 'hard'):
            votes = (X_meta >= 0.5).astype(float)
            vote_share = np.average(votes, axis=1, weights=weights)
            return np.column_stack((1.0 - vote_share, vote_share))

        raise ValueError(
            f"Método de ensemble desconhecido: '{method}'. "
            "Escolha entre 'stacking', 'stacking_logits', 'soft_voting' ou 'hard_voting'."
        )

    def predict(self, X_image=None, X_tabular=None, X_text_raw=None, method='stacking', weights=None, base_preds=None, threshold=None):
        """
        Gera predições de classe (0 ou 1) para 'stacking', 'stacking_logits', 'soft_voting' ou 'hard_voting'.
        """
        probabilities = self.predict_proba(
            X_image, X_tabular, X_text_raw,
            method=method, weights=weights, base_preds=base_preds
        )
        if threshold is None:
            threshold = self.best_threshold_logits if method.lower() in ('stacking_logits', 'logits') else 0.5
        return (probabilities[:, 1] >= threshold).astype(int)