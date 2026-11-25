import React, { useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  Database,
  FileCode2,
  Image as ImageIcon,
  Layers,
  Terminal,
} from 'lucide-react';
import { useAuth } from '../auth/AuthContext';

export const DocsPage: React.FC = () => {
  const { me, accessToken, sessionApiKey } = useAuth();
  const [lang, setLang] = useState<'curl' | 'python' | 'js' | 'batch'>('curl');
  const [copied, setCopied] = useState(false);

  const apiOrigin = import.meta.env.VITE_API_URL || 'http://localhost:8000';
  const sampleKey =
    sessionApiKey || (me?.key_prefix ? `${me.key_prefix}_SEU_SEGREDO_AQUI` : 'dmd_SUA_CHAVE_AQUI');

  const snippets: Record<'curl' | 'python' | 'js' | 'batch', string> = {
    curl: `# 1. Consulta Unitária via Chave de API (X-API-Key)
curl -X POST ${apiOrigin}/v1/domains/analyze \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: ${sampleKey}" \\
  -d '{
    "domain": "moneysavingcentral.co.uk",
    "bypass_cache": false
  }'

# 2. Consulta Unitária via Sessão Bearer JWT
curl -X POST ${apiOrigin}/v1/domains/analyze \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${accessToken ? accessToken.slice(0, 28) + '...' : 'SEU_JWT_AQUI'}" \\
  -d '{"domain": "gemini.google.com"}'`,

    python: `import requests

url = "${apiOrigin}/v1/domains/analyze"
headers = {
    "Content-Type": "application/json",
    "X-API-Key": "${sampleKey}",
}
payload = {
    "domain": "moneysavingcentral.co.uk",
    "bypass_cache": False,
}

resp = requests.post(url, json=payload, headers=headers, timeout=30)
data = resp.json()
predicao = "legítimo" if data["verdict"] == "benign" else "malicioso"
print("Predição:", predicao, "| Score:", data["score"])`,

    js: `const response = await fetch("${apiOrigin}/v1/domains/analyze", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "X-API-Key": "${sampleKey}",
  },
  body: JSON.stringify({
    domain: "moneysavingcentral.co.uk",
    bypass_cache: false,
  }),
});

const result = await response.json();
const predicao = result.verdict === "benign" ? "legítimo" : "malicioso";
console.log("Predição:", predicao, "Score:", result.score);`,

    batch: `# 1. Consumo em Lote (Batch) via HTTP API com concorrência assíncrona
# O utilitário batch_test.py lê um CSV/TXT de domínios (ex.: 5.000 domínios)
# e gera um CSV final no formato: domínio,predicted
export API_KEY="${sampleKey}"

python3 batch_test.py \\
  --input dominios_5k.csv \\
  --output resultado_predicoes.csv \\
  --api-url ${apiOrigin} \\
  --api-key "$API_KEY" \\
  --workers 25 \\
  --format label

# 2. Saída com rótulo numérico binário (0 = legítimo, 1 = malicioso):
python3 batch_test.py \\
  --input dominios_5k.csv \\
  --output resultado_binario.csv \\
  --api-key "$API_KEY" \\
  --workers 25 \\
  --format id

# 3. Exemplo do CSV gerado (resultado_predicoes.csv):
# domínio,predicted
# google.com,benign
# moneysavingcentral.co.uk,malicious`,
  };

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(snippets[lang]);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div>
        <h1 style={{ margin: 0, fontSize: 22 }}>Documentação, Arquitetura &amp; Consumo em Lote</h1>
        <p style={{ margin: '4px 0 0', fontSize: 13.5, color: 'var(--text-secondary)' }}>
          Guia técnico de consumo unitário e em lote (<code className="mono">batch</code>) da API e
          especificação completa da arquitetura do ensemble multimodal.
        </p>
      </div>

      {/* Exemplos de Código + Batch */}
      <div className="card">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            marginBottom: 14,
            flexWrap: 'wrap',
            gap: 10,
          }}
        >
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              type="button"
              onClick={() => setLang('curl')}
              className={`tab-btn ${lang === 'curl' ? 'active' : ''}`}
            >
              <Terminal size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />
              cURL
            </button>
            <button
              type="button"
              onClick={() => setLang('python')}
              className={`tab-btn ${lang === 'python' ? 'active' : ''}`}
            >
              Python (requests)
            </button>
            <button
              type="button"
              onClick={() => setLang('js')}
              className={`tab-btn ${lang === 'js' ? 'active' : ''}`}
            >
              JavaScript (fetch)
            </button>
            <button
              type="button"
              onClick={() => setLang('batch')}
              className={`tab-btn ${lang === 'batch' ? 'active' : ''}`}
            >
              Consumo em Lote (Batch CSV)
            </button>
          </div>

          <button type="button" onClick={handleCopy} className="btn btn-green" style={{ padding: '7px 13px' }}>
            {copied ? <Check size={15} /> : <Copy size={15} />}
            {copied ? 'Copiado!' : 'Copiar Código'}
          </button>
        </div>

        <pre className="code-block">{snippets[lang]}</pre>
      </div>

      {/* Seção dedicada de Consumo via Batch */}
      <div className="card card-green">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
          <FileCode2 size={19} color="var(--green-400)" />
          <h3 style={{ margin: 0, fontSize: 16 }}>
            Como Realizar o Consumo da API em Lote (Batch)
          </h3>
        </div>
        <p style={{ fontSize: 13.5, color: 'var(--text-secondary)', marginTop: 0, lineHeight: 1.6 }}>
          Para avaliar grandes volumes de domínios (por exemplo, listas com 5.000 ou mais domínios),
          utilize o cliente assíncrono <code className="mono">batch_test.py</code> disponível na raiz
          do diretório da API ou implemente um pool HTTP concorrente apontando para{' '}
          <code className="mono">POST /v1/domains/analyze</code> com o cabeçalho{' '}
          <code className="mono">X-API-Key</code>.
        </p>

        <div className="grid-3" style={{ marginTop: 12 }}>
          <div
            style={{
              padding: 12,
              borderRadius: 10,
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 4, color: 'var(--green-400)' }}>
              1. Formato de Entrada
            </div>
            <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              Aceita qualquer arquivo <code className="mono">.csv</code> ou <code className="mono">.txt</code>{' '}
              (com cabeçalho <code className="mono">domain</code>/<code className="mono">domínio</code> ou
              apenas um domínio por linha).
            </div>
          </div>

          <div
            style={{
              padding: 12,
              borderRadius: 10,
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 4, color: 'var(--green-400)' }}>
              2. Concorrência Controlada
            </div>
            <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              O parâmetro <code className="mono">--workers 25</code> dispara requisições assíncronas em
              paralelo com retentativa automática em caso de limite de taxa (<code className="mono">HTTP 429</code>).
            </div>
          </div>

          <div
            style={{
              padding: 12,
              borderRadius: 10,
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 4, color: 'var(--green-400)' }}>
              3. Formato de Saída
            </div>
            <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              Gera um arquivo CSV ordenado exatamente na mesma sequência da entrada contendo as colunas{' '}
              <code className="mono">domínio,predicted</code>.
            </div>
          </div>
        </div>
      </div>

      {/* Arquitetura do Ensemble Multimodal */}
      <div className="card">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 12 }}>
          <Layers size={20} color="var(--green-400)" />
          <div>
            <h2 style={{ margin: 0, fontSize: 17.5 }}>
              Arquitetura do Ensemble Multimodal
            </h2>
            <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
              Especificação técnica das representações de dados, modelos base e meta-modelo de fusão
            </div>
          </div>
        </div>

        <p style={{ fontSize: 13.5, color: 'var(--text-secondary)', lineHeight: 1.6, marginTop: 0 }}>
          O motor de inferência do <strong>Domain Scanner</strong> combina três paradigmas distintos de
          aprendizado de máquina — Visão Computacional, Processamento de Linguagem Natural (LLM) e
          Aprendizado Tabular em Árvores de Decisão — a partir da coleta ativa de rede (DNS, TTL, SOA,
          WHOIS e geolocalização MaxMind GeoLite2) do domínio analisado.
        </p>

        <div className="grid-2" style={{ marginTop: 14 }}>
          {/* 1. Engenharia de Atributos e Tabular */}
          <div
            style={{
              padding: 16,
              borderRadius: 10,
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
              <Database size={17} color="var(--green-400)" />
              <h3 style={{ margin: 0, fontSize: 14.5 }}>
                1. Vetor Tabular (42 Atributos Canônicos) &amp; XGBoost
              </h3>
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.8, color: 'var(--text-secondary)', lineHeight: 1.65 }}>
              <li>
                <strong>Composição (42 atributos):</strong> 13 atributos léxicos e de entropia de Shannon,
                23 atributos de infraestrutura DNS/TTL/SOA/IP/GeoIP (com herança de <code className="mono">MX</code> e{' '}
                <code className="mono">NS</code> do domínio registrado para subdomínios) e 6 atributos
                WHOIS (tempo de vida, tempo ativo, reputação de país CCR/CCA e registrador).
              </li>
              <li>
                <strong>Imputação e Escalonamento:</strong> Quando datas WHOIS não são públicas, os campos{' '}
                <code className="mono">lifetime</code> e <code className="mono">active_time</code> recebem as
                médias aprendidas na base de treinamento (<code className="mono">13.3673</code> e{' '}
                <code className="mono">12.3364</code> anos). O vetor numérico passa então pelo{' '}
                <code className="mono">MinMaxScaler</code> (<code className="mono">tabular_scaler.joblib</code>).
              </li>
              <li>
                <strong>Modelo Tabular:</strong> Classificador <code className="mono">XGBoost</code> (
                <code className="mono">xgboost_seed42.joblib</code>, 800 árvores estimadoras) que produz a
                probabilidade tabular <code className="mono">p_tabular</code>.
              </li>
            </ul>
          </div>

          {/* 2. Dados de Imagem GADF e FastViT */}
          <div
            style={{
              padding: 16,
              borderRadius: 10,
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
              <ImageIcon size={17} color="var(--green-400)" />
              <h3 style={{ margin: 0, fontSize: 14.5 }}>
                2. Representação Visual GADF (42×42) &amp; FastViT
              </h3>
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.8, color: 'var(--text-secondary)', lineHeight: 1.65 }}>
              <li>
                <strong>Transformação GADF:</strong> O vetor dos 42 atributos escalonados no intervalo{' '}
                <code className="mono">[0, 1]</code> é convertido em coordenadas angulares polares{' '}
                <code className="mono">φ = arccos(x)</code> e projetado em uma matriz{' '}
                <em>Gramian Angular Difference Field</em> de dimensão <code className="mono">42×42</code> via{' '}
                <code className="mono">G[i, j] = sin(φ_i - φ_j)</code>.
              </li>
              <li>
                <strong>Codificação Visual:</strong> A matriz <code className="mono">42×42</code> captura as
                correlações trigonométricas par-a-par entre todos os atributos léxicos, DNS e WHOIS, sendo
                exibida em escala de cinza (<em>gray-scale</em>) no painel de inspeção.
              </li>
              <li>
                <strong>Modelo de Visão:</strong> Rede neural híbrida convolucional-transformer{' '}
                <code className="mono">FastViT-T8</code> (<code className="mono">FastViT-GADF-42-Domain-Custom_20.pth</code>)
                que processa o tensor derivado da matriz GADF e emite a probabilidade visual{' '}
                <code className="mono">p_vision</code>.
              </li>
            </ul>
          </div>

          {/* 3. Seções de Prompt e BERT-Base */}
          <div
            style={{
              padding: 16,
              borderRadius: 10,
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
              <Terminal size={17} color="var(--green-400)" />
              <h3 style={{ margin: 0, fontSize: 14.5 }}>
                3. Prompt Textual de 7 Seções &amp; BERT-Base
              </h3>
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.8, color: 'var(--text-secondary)', lineHeight: 1.65 }}>
              <li>
                <strong>Estrutura de 7 Seções:</strong> O prompt textual é construído diretamente a partir dos
                valores reais coletados (sem aplicação de scaler e mantendo <code className="mono">-1</code>{' '}
                quando o WHOIS está ausente), dividido nos marcadores semânticos:{' '}
                <code className="mono">[name]</code>, <code className="mono">[entropy]</code>,{' '}
                <code className="mono">[whois]</code>, <code className="mono">[risk]</code>,{' '}
                <code className="mono">[dns]</code>, <code className="mono">[ttl]</code> e{' '}
                <code className="mono">[soa]</code>.
              </li>
              <li>
                <strong>Modelo de Linguagem (LLM):</strong> Transformer bidirecional{' '}
                <code className="mono">BERT-Base</code> (<code className="mono">BertForSequenceClassification</code>,
                checkpoint <code className="mono">domain-enriched-tokenized-None/best</code>) com tokenização de
                até 512 tokens, gerando a probabilidade semântica <code className="mono">p_llm</code>.
              </li>
            </ul>
          </div>

          {/* 4. Meta-Modelo de Stacking */}
          <div
            style={{
              padding: 16,
              borderRadius: 10,
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
              <Cpu size={17} color="var(--green-400)" />
              <h3 style={{ margin: 0, fontSize: 14.5 }}>
                4. Meta-Modelo de Fusão (Stacking Multimodal)
              </h3>
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.8, color: 'var(--text-secondary)', lineHeight: 1.65 }}>
              <li>
                <strong>Algoritmo do Meta-Modelo:</strong> Regressão Logística supervisionada (
                <code className="mono">scikit-learn LogisticRegression</code> em{' '}
                <code className="mono">meta_model_bert_xgboost.joblib</code>) treinada sobre as probabilidades
                out-of-fold dos três especialistas.
              </li>
              <li>
                <strong>Pesos Aprendidos:</strong> <code className="mono">w_vision = 1.2528</code> (FastViT),{' '}
                <code className="mono">w_llm = 3.6497</code> (BERT-Base),{' '}
                <code className="mono">w_tabular = 2.3501</code> (XGBoost) e intercepto{' '}
                <code className="mono">b = -3.5064</code>.
              </li>
              <li>
                <strong>Decisão Final:</strong> O score final é obtido pela função sigmoide{' '}
                <code className="mono">σ(w_vision·p_vision + w_llm·p_llm + w_tabular·p_tabular + b)</code>.
                Scores <code className="mono">≥ 0.50</code> resultam em predição{' '}
                <strong>MALICIOSO</strong> e scores <code className="mono">&lt; 0.50</code> resultam em predição{' '}
                <strong>LEGÍTIMO</strong>.
              </li>
            </ul>
          </div>
        </div>
      </div>

      {/* Tabela de Endpoints */}
      <div className="card">
        <h3 style={{ marginTop: 0, fontSize: 15.5 }}>Resumo dos Endpoints Principais</h3>
        <table className="data-table">
          <thead>
            <tr>
              <th>Método</th>
              <th>Rota</th>
              <th>Autenticação</th>
              <th>Descrição</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td className="mono" style={{ color: 'var(--green-400)' }}>POST</td>
              <td className="mono">/v1/auth/signup · /signup/verify</td>
              <td>Pública + OTP</td>
              <td>Cadastro com validação de maioridade (18+) e confirmação por OTP.</td>
            </tr>
            <tr>
              <td className="mono" style={{ color: 'var(--green-400)' }}>POST</td>
              <td className="mono">/v1/auth/login · /login/verify</td>
              <td>Pública + OTP</td>
              <td>Login em duas etapas e emissão de tokens JWT Bearer.</td>
            </tr>
            <tr>
              <td className="mono" style={{ color: 'var(--green-400)' }}>GET / POST</td>
              <td className="mono">/v1/me · /v1/keys</td>
              <td>Bearer JWT</td>
              <td>Consulta de perfil e emissão/rotação/revogação de chaves <code className="mono">dmd_...</code>.</td>
            </tr>
            <tr>
              <td className="mono" style={{ color: 'var(--green-400)' }}>POST</td>
              <td className="mono">/v1/domains/analyze</td>
              <td>X-API-Key ou JWT</td>
              <td>Executa coleta DNS/WHOIS, gera imagem GADF, prompt textual e retorna a predição.</td>
            </tr>
            <tr>
              <td className="mono" style={{ color: 'var(--green-400)' }}>GET</td>
              <td className="mono">/v1/usage</td>
              <td>Bearer JWT</td>
              <td>Métricas de predições legítimas e maliciosas, cotas e histórico paginado.</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
};
