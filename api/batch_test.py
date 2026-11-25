#!/usr/bin/env python3
"""
Script de teste em lote (`batch_test.py`) para avaliar múltiplos domínios (ex.: 5.000 domínios de um CSV)
contra a Domain Detection API e salvar um CSV final com as colunas `domínio,predicted`.

Exemplos de uso:
  1. Testando contra o servidor HTTP rodando em http://localhost:8000 (auto-provisiona a API Key se não informada):
     python3 batch_test.py --input meus_5k_dominios.csv --output resultado_5k.csv

  2. Usando uma API Key já existente e 30 requisições simultâneas:
     python3 batch_test.py --input meus_5k_dominios.csv --output resultado_5k.csv --api-key "$API_KEY" --workers 30

  3. Modo direto em processo (sem precisar do uvicorn aberto e sem rate limit HTTP):
     python3 batch_test.py --input meus_5k_dominios.csv --output resultado_5k.csv --direct
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_KEY_LOCK = threading.Lock()
_CURRENT_API_KEY: str = ""


def sanitize_domain_input(raw: str) -> str:
    """
    Limpa URLs (ex.: 'https://www.rencontres-arles.com/path:8080') extraindo apenas o nome do domínio
    conforme `clean_domain` e `remove_www_prefix` de `data/less-is-more/dns-enrich.py` e `data/filterdata.py`.
    """
    val = (raw or "").strip().strip('"').strip("'").lower()
    if not val:
        return ""
    if "://" in val or val.startswith("//"):
        parsed = urllib.parse.urlparse(val if "://" in val else f"http:{val}")
        host = parsed.netloc or parsed.path
    else:
        host = val.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if "@" in host:
        host = host.rsplit("@", 1)[-1]
    host = host.split(":", 1)[0].strip().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    req_headers = {"Accept": "application/json", **(headers or {})}
    data_bytes = None
    if payload is not None:
        data_bytes = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data_bytes, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body) if body else {}
        except Exception:
            parsed = {"raw_error": body}
        return err.code, parsed


def ensure_api_key(base_url: str, provided_key: str | None) -> str:
    """Usa a chave fornecida ou cria automaticamente um usuário/chave temporária no servidor local."""
    if provided_key and provided_key.strip():
        return provided_key.strip()

    ts = int(time.time())
    email = f"batch_{ts}@teste.com"
    username = f"batch_{ts}"
    password = "StrongPassword!123"

    status_code, _ = _http_json(
        "POST",
        f"{base_url}/v1/auth/signup",
        payload={
            "username": username,
            "first_name": "Batch",
            "last_name": "Tester",
            "birth_date": "1998-05-10",
            "email": email,
            "password": password,
        },
    )
    if status_code not in (200, 201, 202):
        raise RuntimeError(f"Falha ao criar usuário de lote em {base_url}/v1/auth/signup (HTTP {status_code}).")

    _, otp_resp = _http_json(
        "GET",
        f"{base_url}/v1/auth/dev/otp?email={urllib.parse.quote(email)}",
    )
    otp = otp_resp.get("otp")
    if not otp:
        raise RuntimeError("Não foi possível obter o OTP em /v1/auth/dev/otp. Passe --api-key manualmente.")

    _, verify_resp = _http_json(
        "POST",
        f"{base_url}/v1/auth/signup/verify",
        payload={"email": email, "token": str(otp)},
    )
    token = verify_resp.get("access_token")
    if not token:
        raise RuntimeError(f"Falha ao validar OTP: {verify_resp}")

    _, key_resp = _http_json(
        "POST",
        f"{base_url}/v1/keys",
        payload={"name": f"batch-key-{ts}"},
        headers={"Authorization": f"Bearer {token}"},
    )
    api_key = key_resp.get("key")
    if not api_key:
        raise RuntimeError(f"Falha ao criar chave de API: {key_resp}")

    print(f"[AUTH] API Key gerada automaticamente: {api_key}")
    return str(api_key)


def read_domains_from_csv(input_csv: Path, domain_col: str | None = None, limit: int | None = None) -> list[str]:
    """
    Lê os domínios do CSV de entrada detectando automaticamente a coluna
    (`domain`, `domínio`, `dominio`, `name`, `url` ou a primeira coluna).
    """
    if not input_csv.is_file():
        raise FileNotFoundError(f"Arquivo CSV de entrada não encontrado: {input_csv}")

    domains: list[str] = []
    with input_csv.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        reader = csv.reader(f)
        first_row = next(reader, None)
        if not first_row:
            return []

        candidate_headers = {"domain", "domínio", "dominio", "name", "hostname", "host", "url"}
        col_idx = 0
        has_header = False

        if domain_col:
            norm_target = domain_col.strip().lower()
            for idx, col_name in enumerate(first_row):
                if col_name.strip().lower() == norm_target:
                    col_idx = idx
                    has_header = True
                    break
        else:
            for idx, col_name in enumerate(first_row):
                if col_name.strip().lower() in candidate_headers:
                    col_idx = idx
                    has_header = True
                    break

        if not has_header:
            first_val = first_row[col_idx].strip()
            if first_val and "." in first_val:
                domains.append(first_val)

        for row in reader:
            if not row or col_idx >= len(row):
                continue
            val = row[col_idx].strip()
            if val:
                domains.append(val)
                if limit and len(domains) >= limit:
                    break

    return domains[:limit] if limit else domains


def _format_prediction(verdict: str, label_id: int, output_format: str) -> str | int:
    if output_format == "id":
        return int(label_id)
    return str(verdict)


def analyze_one_http(
    idx: int,
    raw_domain: str,
    base_url: str,
    api_key: str,
    output_format: str,
    timeout: float,
    max_retries: int = 5,
) -> tuple[int, str, str | int]:
    """
    Envia `POST /v1/domains/analyze` para um domínio com:
    - Retry automático em caso de HTTP 429 (Rate Limit);
    - Re-autenticação automática em caso de HTTP 401 (`unauthorized`), que ocorre quando
      o `uvicorn --reload` reinicia o servidor em memória durante a execução do lote.
    """
    global _CURRENT_API_KEY
    url = f"{base_url}/v1/domains/analyze"
    clean_dom = sanitize_domain_input(raw_domain)

    for attempt in range(max_retries):
        active_key = _CURRENT_API_KEY or api_key
        headers = {"X-API-Key": active_key}
        try:
            status_code, resp = _http_json(
                "POST",
                url,
                payload={"domain": clean_dom},
                headers=headers,
                timeout=timeout,
            )
            if status_code == 200:
                verdict = str(resp.get("verdict", "benign"))
                label_id = int(resp.get("label_id", 1 if verdict == "malicious" else 0))
                return idx, raw_domain, _format_prediction(verdict, label_id, output_format)
            if status_code == 401:
                with _KEY_LOCK:
                    if _CURRENT_API_KEY == active_key:
                        try:
                            _CURRENT_API_KEY = ensure_api_key(base_url, None)
                        except Exception:
                            time.sleep(1.0)
                continue
            if status_code == 429:
                wait_s = min(15.0, 2.0 * (attempt + 1))
                time.sleep(wait_s)
                continue
            err_code = resp.get("error", {}).get("code", f"HTTP_{status_code}")
            return idx, raw_domain, f"ERROR:{err_code}"
        except Exception as exc:
            if attempt == max_retries - 1:
                return idx, raw_domain, f"ERROR:{type(exc).__name__}"
            time.sleep(0.5)

    return idx, raw_domain, "ERROR:MAX_RETRIES"


async def run_direct_batch(
    domains: list[str],
    workers: int,
    output_format: str,
) -> list[tuple[str, str | int]]:
    """Executa a análise diretamente via `DomainAnalysisService` em processo (sem overhead HTTP)."""
    from app.auth.service import AuthService
    from app.db.repository import InMemoryRepository
    from app.domains.service import DomainAnalysisService
    from app.keys.service import ApiKeyService

    repo = InMemoryRepository()
    auth = AuthService(repo=repo)
    keys = ApiKeyService(repo=repo)
    service = DomainAnalysisService(repo=repo)
    service._ensemble.load_models()

    await auth.signup(
        {
            "username": "batch_direct",
            "first_name": "Batch",
            "last_name": "Direct",
            "birth_date": "1998-05-10",
            "email": "direct@teste.com",
            "password": "StrongPassword!123",
        }
    )
    otp = auth.get_last_otp_for_testing("direct@teste.com")
    session = await auth.verify_signup_otp("direct@teste.com", str(otp))
    profile = await auth.authenticate_jwt(session["access_token"])
    created_key = await keys.create_key(profile, name="direct-key")
    auth_ctx = await keys.validate_api_key_secret(created_key["key"])

    sem = asyncio.Semaphore(max(1, workers))
    results: list[tuple[str, str | int]] = [("", "")] * len(domains)
    completed = 0
    total = len(domains)
    t0 = time.perf_counter()

    async def _worker(i: int, dom: str) -> None:
        nonlocal completed
        async with sem:
            try:
                clean_dom = sanitize_domain_input(dom)
                res = await service.analyze_domain(clean_dom, auth_ctx=auth_ctx)
                verdict = str(res["verdict"])
                label_id = int(res["label_id"])
                pred: str | int = _format_prediction(verdict, label_id, output_format)
            except Exception as exc:
                pred = f"ERROR:{ getattr(exc, 'code', type(exc).__name__) }"
            results[i] = (dom, pred)
            completed += 1
            if completed % 50 == 0 or completed == total:
                elapsed = max(0.001, time.perf_counter() - t0)
                rate = completed / elapsed
                print(
                    f"\r[PROGRESSO] {completed}/{total} ({completed/total:.1%}) | {rate:.1f} dom/s",
                    end="",
                    flush=True,
                )

    await asyncio.gather(*(_worker(i, d) for i, d in enumerate(domains)))
    print()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Testa a API em lote a partir de um CSV de domínios e gera CSV com 'domínio,predicted'."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Caminho do CSV de entrada contendo os domínios (ex.: 5k_domains.csv).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("predictions.csv"),
        help="Caminho do CSV de saída com as colunas 'domínio,predicted' (padrão: predictions.csv).",
    )
    parser.add_argument(
        "--column",
        "-c",
        type=str,
        default=None,
        help="Nome da coluna de domínio no CSV de entrada (detectado automaticamente se omitido).",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="URL base da API (padrão: http://localhost:8000).",
    )
    parser.add_argument(
        "--api-key",
        "-k",
        type=str,
        default=None,
        help="Chave X-API-Key (dmd_...). Se omitida, o script gera uma automaticamente no servidor local.",
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=25,
        help="Número de requisições paralelas (padrão: 25).",
    )
    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=None,
        help="Limita o número de domínios lidos do CSV (ex.: 5000).",
    )
    parser.add_argument(
        "--format",
        choices=["label", "id"],
        default="label",
        help="Formato da coluna 'predicted': 'label' ('malicious'/'benign') ou 'id' (1/0). Padrão: label.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Timeout por requisição em segundos (padrão: 30.0).",
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Executa diretamente no pipeline Python em vez de via HTTP (dispensa uvicorn rodando).",
    )

    args = parser.parse_args()
    domains = read_domains_from_csv(args.input, domain_col=args.column, limit=args.limit)
    if not domains:
        print(f"[ERRO] Nenhum domínio encontrado em {args.input}.", file=sys.stderr)
        sys.exit(1)

    total = len(domains)
    print(f"[INFO] {total} domínios carregados de '{args.input}'.")
    t0 = time.perf_counter()

    if args.direct:
        print(f"[MODO DIRETO] Executando com {args.workers} workers assíncronos...")
        ordered_results = asyncio.run(
            run_direct_batch(domains, workers=args.workers, output_format=args.format)
        )
    else:
        global _CURRENT_API_KEY
        base_url = args.url.rstrip("/")
        api_key = ensure_api_key(base_url, args.api_key)
        _CURRENT_API_KEY = api_key
        print(f"[MODO HTTP] Enviando para {base_url}/v1/domains/analyze com {args.workers} workers...")

        ordered_results = [("", "")] * total
        completed = 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [
                pool.submit(
                    analyze_one_http,
                    i,
                    dom,
                    base_url,
                    api_key,
                    args.format,
                    args.timeout,
                )
                for i, dom in enumerate(domains)
            ]
            for fut in as_completed(futures):
                idx, dom, pred = fut.result()
                ordered_results[idx] = (dom, pred)
                completed += 1
                if completed % 50 == 0 or completed == total:
                    elapsed = max(0.001, time.perf_counter() - t0)
                    rate = completed / elapsed
                    print(
                        f"\r[PROGRESSO] {completed}/{total} ({completed/total:.1%}) | {rate:.1f} dom/s",
                        end="",
                        flush=True,
                    )
        print()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["domínio", "predicted"])
        writer.writerows(ordered_results)

    elapsed_total = time.perf_counter() - t0
    mal_count = sum(1 for _, p in ordered_results if str(p) in {"malicious", "1"})
    ben_count = sum(1 for _, p in ordered_results if str(p) in {"benign", "0"})
    err_count = total - mal_count - ben_count

    print(
        f"[CONCLUÍDO] Salvo em '{args.output}' em {elapsed_total:.2f}s "
        f"| benign={ben_count} | malicious={mal_count} | erros={err_count}"
    )


if __name__ == "__main__":
    main()
