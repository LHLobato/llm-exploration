# Guia Passo a Passo: Conexão com o Supabase / PostgreSQL

Este guia explica se você precisa criar o banco no Supabase, como aplicar o schema SQL ([`sql/001_init_schema.sql`](file:///home/lhslobato/llm-exploration/api/sql/001_init_schema.sql)), como configurar o `.env` e o que rodar depois para testar a API de ponta a ponta.

---

## 1. Preciso criar o banco no Supabase agora?

Você tem **duas opções**:

1. **Testar imediatamente SEM criar banco (Modo In-Memory — padrão)**:
   - Se você só quer testar o pipeline de detecção, os endpoints REST (`/v1/auth/*`, `/v1/keys/*`, `/v1/domains/analyze`, `/v1/usage`) e os modelos em [`models/`](file:///home/lhslobato/llm-exploration/api/models/), **não precisa criar nada no Supabase agora**.
   - Quando `USE_POSTGRES_DB=false` (padrão), a API usa automaticamente o [`InMemoryRepository`](file:///home/lhslobato/llm-exploration/api/app/db/repository.py#L89-L279), que simula todas as tabelas e constraints em memória RAM.

2. **Conectar ao Supabase (Cloud ou Local via CLI/Docker) para persistência real**:
   - Quando quiser que os usuários, chaves de API (`dmd_live_...`), cache de análises de domínios e histórico de uso fiquem salvos permanentemente no PostgreSQL do Supabase, siga os passos abaixo.

---

## 2. Passo a Passo para Criar e Configurar o Banco no Supabase

### Passo 2.1 — Criar o Projeto no Supabase
1. Acesse [https://supabase.com/dashboard](https://supabase.com/dashboard) e clique em **New Project**.
2. Escolha um nome (ex.: `domain-detection-api`), defina uma **Database Password** forte (guarde essa senha!) e selecione a região mais próxima (ex.: *South America (São Paulo)*).
3. Aguarde ~1–2 minutos até o banco PostgreSQL ficar com status **Active**.

*(Alternativa Local: se preferir rodar o Supabase localmente via Docker, basta executar `npx supabase init && npx supabase start` na pasta do projeto).*

---

### Passo 2.2 — Criar as Tabelas (Executar a Migration SQL)
Depois que o projeto estiver criado no Supabase, você precisa criar as 5 tabelas da aplicação (`public.profiles`, `public.api_keys`, `public.domain_analyses`, `public.api_requests`, `public.otp_audit`).

O script completo já está pronto em [`sql/001_init_schema.sql`](file:///home/lhslobato/llm-exploration/api/sql/001_init_schema.sql). Você pode executá-lo de **duas formas**:

#### Opção A: Pelo Painel Web do Supabase (Mais rápido)
1. No menu lateral do Supabase Dashboard, clique em **SQL Editor** -> **New query**.
2. Copie todo o conteúdo do arquivo [`sql/001_init_schema.sql`](file:///home/lhslobato/llm-exploration/api/sql/001_init_schema.sql) e cole no editor.
3. Clique em **Run** (ou `Ctrl + Enter`).
4. Você verá a mensagem `Success. No rows returned`. Se abrir a aba **Table Editor**, verá as tabelas:
   - `profiles`
   - `api_keys` (e a view `user_api_keys_safe`)
   - `domain_analyses`
   - `api_requests`
   - `otp_audit`

#### Opção B: Via terminal com `psql`
Se você tiver o cliente `psql` instalado, basta rodar:
```bash
psql "postgresql://postgres:[SUA_SENHA]@db.[SEU_PROJECT_REF].supabase.co:5432/postgres" \
  -f /home/lhslobato/llm-exploration/api/sql/001_init_schema.sql
```

---

### Passo 2.3 — Coletar as Credenciais no Supabase Dashboard
No painel do seu projeto Supabase:
1. Vá em **Project Settings** (ícone de engrenagem) -> **Database**:
   - Em **Connection string** -> aba **URI**, copie a URL de conexão (modo *Direct* na porta `5432` ou *Session Pooler* na porta `5432`) e substitua `[YOUR-PASSWORD]` pela senha que você criou no Passo 2.1.
2. Vá em **Project Settings** -> **API**:
   - Copie a **Project URL** (`SUPABASE_URL`);
   - Copie a chave **`anon` `public`** (`SUPABASE_ANON_KEY`);
   - Copie a chave **`service_role` `secret`** (`SUPABASE_SERVICE_ROLE_KEY`);
   - Copie o **JWT Secret** (`SUPABASE_JWT_SECRET`).

---

### Passo 2.4 — Configurar o arquivo `.env` na pasta `api/`
Crie um arquivo `/home/lhslobato/llm-exploration/api/.env` (ou exporte as variáveis no terminal) com os valores coletados:

```env
# Ativa a persistência real no PostgreSQL do Supabase
USE_POSTGRES_DB=true

# String de conexão PostgreSQL do Supabase
DATABASE_URL=postgresql://postgres:SUA_SENHA_AQUI@db.SEU_PROJECT_REF.supabase.co:5432/postgres

# Credenciais da API do Supabase
SUPABASE_URL=https://SEU_PROJECT_REF.supabase.co
SUPABASE_ANON_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
SUPABASE_SERVICE_ROLE_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
SUPABASE_JWT_SECRET=seu-jwt-secret-do-supabase-com-pelo-menos-32-chars

# Segredo (Pepper) para hash HMAC-SHA256 das chaves de API (gere uma string aleatória de 32+ chars)
API_KEY_PEPPER=troque-por-um-segredo-forte-de-32-bytes-em-producao

# Modelos e Tabelas (já configurados por padrão para api/models e api/tables)
EAGER_LOAD_MODELS=true
INFERENCE_DEVICE=cuda
TABLES_DIR=/home/lhslobato/llm-exploration/api/tables
CNN_CHECKPOINT=/home/lhslobato/llm-exploration/api/models/ResNet18-SEQ-42-Domain-Custom_20.pth
MLP_CHECKPOINT=/home/lhslobato/llm-exploration/api/models/hist_gradient_boosting_seed42.joblib
LLM_CHECKPOINT=/home/lhslobato/llm-exploration/api/models/domain-enriched-tokenized-1B/best
```

---

## 3. O que rodar depois de criar e configurar?

### 3.1 — Rodar os testes automatizados (`pytest`)
Para validar que todo o código, as tabelas de risco (`CCR`/`CCA`) e os modelos estão funcionando:

```bash
cd /home/lhslobato/llm-exploration/api
pytest -v
```

### 3.2 — Subir o servidor da API (`uvicorn`)
Carregue o `.env` e inicie o servidor FastAPI:

```bash
cd /home/lhslobato/llm-exploration/api
set -a && [ -f .env ] && source .env && set +a
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Quando `USE_POSTGRES_DB=true`, você verá no log de inicialização:
```text
INFO Connected to PostgreSQL/Supabase database pool.
INFO Starting Domain Detection API v0.1.0
```

### 3.3 — Testar o fluxo completo (Cadastro -> Chave de API -> Análise de Domínio)

Com o servidor rodando em `http://localhost:8000` (você também pode usar a interface visual em `http://localhost:8000/docs`), teste o fluxo completo via terminal:

#### 1. Verificar saúde do serviço
```bash
curl -s http://localhost:8000/readyz
```

#### 2. Criar conta de usuário (`POST /v1/auth/signup`)
```bash
curl -s -X POST http://localhost:8000/v1/auth/signup \
  -H "Content-Type: application/json" \
  -d '{
    "username": "lhslobato",
    "first_name": "Luis",
    "last_name": "Lobato",
    "birth_date": "1998-05-10",
    "email": "luis@exemplo.com",
    "password": "StrongPassword!123"
  }'
```

#### 3. Analisar um domínio (`POST /v1/domains/analyze`)
Assim que confirmar o OTP e gerar sua chave `dmd_live_...` em `POST /v1/keys`:
```bash
curl -s -X POST http://localhost:8000/v1/domains/analyze \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dmd_live_SUA_CHAVE_AQUI" \
  -d '{
    "domain": "moneysavingcentral.co.uk",
    "bypass_cache": false
  }'
```

A resposta retornará o veredito (`malicious` ou `benign`), o `score` do ensemble, os scores individuais (`vision_cnn`, `tabular_mlp`, `text_llm`), os **42 atributos** agrupados (com `CCR` e `CCA` alinhados às novas tabelas), o prompt estruturado de 7 seções e a imagem GADF 42×42 em Base64, além de gravar automaticamente os registros nas tabelas `public.domain_analyses` e `public.api_requests` do Supabase.
