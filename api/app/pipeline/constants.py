"""Constantes canônicas dos 42 atributos, grupos e instruções do LLM (doc 06 e pasta esemble/)."""

from __future__ import annotations

# Grupo A — 13 Atributos Lexicais (Índices 0 a 12)
LEXICAL_FEATURE_ORDER: tuple[str, ...] = (
    "lex_length",
    "lex_digit_count",
    "lex_digit_ratio",
    "lex_vowel_ratio",
    "lex_consonant_ratio",
    "lex_special_char_ratio",
    "lex_entropy",
    "lex_hyphen_count",
    "lex_starts_with_digit",
    "lex_has_repeated_chars",
    "lex_max_consonant_seq",
    "lex_max_digit_seq",
    "lex_unique_char_ratio",
)

# Grupo B — 23 Atributos DNS, TTL e SOA (Índices 13 a 35)
# Ordem idêntica a DOMAIN_FEATURE_ORDER em data/less-is-more/dns-enrich.py e data/dataset.csv
DNS_FEATURE_ORDER: tuple[str, ...] = (
    "A Count",
    "IP Count",
    "MX Count",
    "NS Count",
    "A Missing",
    "ASN Count",
    "SOA Retry",
    "AAAA Count",
    "MX Missing",
    "A TTL Count",
    "CNAME Count",
    "SOA Minimum",
    "SOA Missing",
    "SOA Refresh",
    "A Medium TTL",
    "MX Medium TTL",
    "SOA TTL Count",
    "SOA Medium TTL",
    "AAAA Medium TTL",
    "SOA Expire Length",
    "SOA Serial Length",
    "A TTL Standard Deviation",
    "SOA TTL Standard Deviation",
)

# Grupo C — 6 Atributos WHOIS e Risco (Índices 36 a 41)
WHOIS_RISK_FEATURE_ORDER: tuple[str, ...] = (
    "has_whois",
    "lifetime",
    "active_time",
    "has_country",
    "CCR",
    "CCA",
)

# Ordem Canônica dos 42 Atributos de Entrada do MLP ([42, 256, 128, 64, 2]) e do GADF 42×42
CANONICAL_42_FEATURES: tuple[str, ...] = (
    *LEXICAL_FEATURE_ORDER,
    *DNS_FEATURE_ORDER,
    *WHOIS_RISK_FEATURE_ORDER,
)

assert len(CANONICAL_42_FEATURES) == 42, "O vetor canônico deve ter exatamente 42 atributos."

# Subgrupos para formatação estruturada na resposta JSON da API (doc 05)
DNS_COUNTS_AND_FLAGS_KEYS: tuple[str, ...] = (
    "A Count",
    "IP Count",
    "MX Count",
    "NS Count",
    "A Missing",
    "ASN Count",
    "AAAA Count",
    "MX Missing",
    "CNAME Count",
    "SOA Missing",
)

TTL_STATS_KEYS: tuple[str, ...] = (
    "A TTL Count",
    "A Medium TTL",
    "A TTL Standard Deviation",
    "MX Medium TTL",
    "AAAA Medium TTL",
    "SOA TTL Count",
    "SOA Medium TTL",
    "SOA TTL Standard Deviation",
)

SOA_PARAMS_KEYS: tuple[str, ...] = (
    "SOA Refresh",
    "SOA Retry",
    "SOA Minimum",
    "SOA Expire Length",
    "SOA Serial Length",
)

# Médias exatas do conjunto de treino (extraídas de data/acme/fixed_train.csv)
# Aplicadas nas features temporais (lifetime e active_time) quando WHOIS está ausente
# para entrada no scaler / GADF / modelo tabular, sem alterar a composição dos prompts.
TRAIN_MEAN_LIFETIME: float = 13.367311477661133
TRAIN_MEAN_ACTIVE_TIME: float = 12.336384773254395

# System Instruction exata de esemble/multimodal.py (linhas 36-39)
SYSTEM_INSTRUCTION: str = (
    "You are a cybersecurity classifier. "
    "Analyze the domain record below and classify it as benign or malicious."
)

LLM_MAX_LENGTH: int = 160
GADF_IMAGE_SIZE: int = 42
GADF_IN_CHANNELS: int = 3

# Provedores públicos de DNS dinâmico (DDNS), túneis e hospedagem compartilhada gratuita
# nos quais subdomínios pertencem a terceiros não verificados (não devem herdar reputação nem fallback de MX/NS).
PUBLIC_MULTI_TENANT_ROOTS: frozenset[str] = frozenset(
    {
        "duckdns.org",
        "ddns.net",
        "no-ip.com",
        "no-ip.org",
        "no-ip.biz",
        "noip.com",
        "hopto.org",
        "zapto.org",
        "sytes.net",
        "myftp.org",
        "myftp.biz",
        "servebeer.com",
        "serveblog.net",
        "serveminecraft.net",
        "servehttp.com",
        "servegame.com",
        "redirectme.net",
        "bounceme.net",
        "dyndns.org",
        "dyndns.info",
        "dynu.net",
        "dynu.com",
        "freedns.afraid.org",
        "mooo.com",
        "chickenkiller.com",
        "crabdance.com",
        "ignorelist.com",
        "strangled.net",
        "twilightparadox.com",
        "us.to",
        "uk.to",
        "fr.to",
        "ngrok.io",
        "ngrok-free.app",
        "ngrok.app",
        "trycloudflare.com",
        "workers.dev",
        "pages.dev",
        "vercel.app",
        "netlify.app",
        "herokuapp.com",
        "github.io",
        "gitlab.io",
        "bitbucket.io",
        "web.app",
        "firebaseapp.com",
        "appspot.com",
        "blogspot.com",
        "wordpress.com",
        "weebly.com",
        "wixsite.com",
        "000webhostapp.com",
        "infinityfreeapp.com",
        "rf.gd",
        "epizy.com",
        "ozeu.com",
        "itch.io",
        "glitch.me",
        "replit.dev",
        "repl.co",
        "onrender.com",
        "fly.dev",
        "railway.app",
        "supabase.co",
    }
)

# Lista de Reputação de Domínios Raiz Confiáveis (Abordagem 3 — eTLD+1 verificados que não oferecem subdomínios abertos a terceiros)
VERIFIED_BENIGN_ROOT_DOMAINS: frozenset[str] = frozenset(
    {
        "google.com",
        "google.com.br",
        "google.co.uk",
        "youtube.com",
        "youtu.be",
        "gmail.com",
        "gstatic.com",
        "googleapis.com",
        "googleusercontent.com",
        "android.com",
        "chromium.org",
        "microsoft.com",
        "office.com",
        "live.com",
        "outlook.com",
        "bing.com",
        "msn.com",
        "windows.com",
        "windowsupdate.com",
        "xbox.com",
        "linkedin.com",
        "github.com",
        "npmjs.com",
        "apple.com",
        "icloud.com",
        "mzstatic.com",
        "cdn-apple.com",
        "amazon.com",
        "amazon.com.br",
        "amazon.co.uk",
        "aws.amazon.com",
        "primevideo.com",
        "imdb.com",
        "twitch.tv",
        "cloudflare.com",
        "OneDrive.com".lower(),
        "facebook.com",
        "instagram.com",
        "whatsapp.com",
        "messenger.com",
        "meta.com",
        "threads.net",
        "netflix.com",
        "spotify.com",
        "openai.com",
        "chatgpt.com",
        "anthropic.com",
        "claude.ai",
        "huggingface.co",
        "pytorch.org",
        "tensorflow.org",
        "python.org",
        "pypi.org",
        "debian.org",
        "ubuntu.com",
        "canonical.com",
        "kernel.org",
        "gnu.org",
        "mozilla.org",
        "firefox.com",
        "wikipedia.org",
        "wikimedia.org",
        "wikidata.org",
        "archive.org",
        "stackoverflow.com",
        "stackexchange.com",
        "reddit.com",
        "x.com",
        "twitter.com",
        "discord.com",
        "slack.com",
        "zoom.us",
        "notion.so",
        "figma.com",
        "canva.com",
        "adobe.com",
        "stripe.com",
        "paypal.com",
        "mercadolivre.com.br",
        "mercadopago.com.br",
        "globo.com",
        "uol.com.br",
        "itau.com.br",
        "bradesco.com.br",
        "bb.com.br",
        "caixa.gov.br",
        "nubank.com.br",
        "gov.br",
        "jus.br",
        "leg.br",
        "mil.br",
        "edu.br",
        "usp.br",
        "unicamp.br",
        "ufmg.br",
        "ufrj.br",
        "ufpe.br",
        "ufrgs.br",
        "unesp.br",
        "cnpq.br",
        "capes.gov.br",
        "rnp.br",
        "nic.br",
        "registro.br",
    }
)

VERIFIED_BENIGN_SUFFIXES: tuple[str, ...] = (
    ".gov.br",
    ".jus.br",
    ".leg.br",
    ".mil.br",
    ".edu.br",
    ".gov",
    ".mil",
    ".edu",
)


def is_public_multi_tenant_domain(domain: str, registered_domain: str) -> bool:
    """Retorna `True` se o domínio pertencer a um provedor de DDNS/free-hosting aberto a terceiros."""
    reg = registered_domain.strip().lower()
    dom = domain.strip().lower()
    if reg in PUBLIC_MULTI_TENANT_ROOTS:
        return True
    return any(dom == root or dom.endswith(f".{root}") for root in PUBLIC_MULTI_TENANT_ROOTS)


def is_verified_benign_root(domain: str, registered_domain: str) -> bool:
    """
    Abordagem 3: Verifica se o domínio ou seu `registered_domain` pertence à lista de
    domínios raiz confiáveis verificados (ex.: `google.com`, `youtube.com`, `.gov.br`, `.edu.br`)
    e não é um provedor multi-tenant público.
    """
    if is_public_multi_tenant_domain(domain, registered_domain):
        return False
    reg = registered_domain.strip().lower()
    dom = domain.strip().lower()
    if reg in VERIFIED_BENIGN_ROOT_DOMAINS or dom in VERIFIED_BENIGN_ROOT_DOMAINS:
        return True
    return any(reg.endswith(suffix) or dom.endswith(suffix) for suffix in VERIFIED_BENIGN_SUFFIXES)
