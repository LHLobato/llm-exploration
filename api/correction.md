# Correções a serem aplicadasaplicadas

## Modelos

Os modelos que irão compor o ensemble estão agora na pasta api/models. Nela estão o scaler que deve ser aplicado para os dados tabulares (geração das imagens e entrada para modelo tabular, não deve ser aplicado na composição dos prompts enriquecidos), os três modelos do ensemble, e o meta modelo treinado. A inferência do ensemble está de acordo com o código presente em multimodal.py e test.py do diretório llm-exploration/esemble. 

Logo, pipeline:aplicadas

consulta dos dados -> aplicação de scaler -> geração das imagens | entrada para tabular | composição dos prompts (sem aplicar scaler) -> entradas para os ensembles. 

## Preenchimento de dados

### País/ASN
Preencher CCA e CCR de acordo com as tabelas, caso não tenha país e nem ASN preencher com os valores para UNKWNOWN.


### WHOIS

Preencher com a media do conjunto de treino (extraia de fixed_train.csv e deixe hardcoded no código de inferência) para as features temporais (não fazer esse preenchimento na composição de prompts)
