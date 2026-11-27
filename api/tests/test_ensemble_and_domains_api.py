"""Testes do Incremento 4: Motor `Domain_Ensemble` (`esemble/`) e Serviço `/v1/domains/analyze`."""

from __future__ import annotations

import asyncio

import pytest

from app.auth.service import AuthService
from app.core.exceptions import InvalidDomainError, NotFoundError
from app.db.repository import InMemoryRepository
from app.domains.service import DomainAnalysisService
from app.keys.service import ApiKeyService
from app.pipeline.collectors.dns_collector import DnsCollectionResult, default_empty_dns_features
from app.pipeline.collectors.whois_collector import WhoisAndRiskResult
from app.pipeline.features.builder import FeatureVectorBuilder
from app.pipeline.features.lexical import extract_lexical_features
from app.pipeline.inference.ensemble import Domain_Ensemble
from app.pipeline.renderers.gadf import render_gadf_42x42
from app.pipeline.renderers.prompt import build_structured_prompt


class _MockDnsCollector:
    def __init__(self, features: dict[str, float], ips: list[str]) -> None:
        self._features = features
        self._ips = ips

    async def collect(self, domain: str) -> DnsCollectionResult:
        return DnsCollectionResult(
            features=dict(self._features),
            evidence={
                "a_records": list(self._ips),
                "aaaa_records": [],
                "mx_records": [],
                "ns_records": ["ns1.duckdns.org", "ns2.duckdns.org"],
                "cname_records": [],
                "soa": {
                    "mname": "ns1.duckdns.org",
                    "serial": 2026110601,
                    "refresh": 43200,
                    "retry": 3600,
                    "expire": 604800,
                    "minimum": 3601,
                    "ttl": 3601,
                },
            },
            resolved_ips=list(self._ips),
            partial=False,
            notes=[],
        )


class _MockWhoisCollector:
    def __init__(self, features: dict[str, float]) -> None:
        self._features = features

    async def collect(
        self,
        registered_domain: str,
        resolved_ips: list[str] | None = None,
        domain: str | None = None,
    ) -> WhoisAndRiskResult:
        return WhoisAndRiskResult(
            features=dict(self._features),
            whois_evidence={
                "present": bool(self._features.get("has_whois", 0.0)),
                "creation_date": None,
                "updated_date": None,
                "expiration_date": None,
                "registrar": None,
            },
            geo_asn_evidence={
                "countries": ["US"] if self._features.get("has_country") else [],
                "asns": ["AS16509"],
                "ccr": self._features.get("CCR", 0.0),
                "cca": self._features.get("CCA", 0.0),
            },
            resolved_asn_count=1,
            partial=False,
            notes=[],
        )


def test_domain_ensemble_combines_three_modalities_and_exposes_meta_model() -> None:
    ensemble = Domain_Ensemble(eager_load=False)
    # Verifica compatibilidade com esemble/test.py (linha 73: ensemble.meta_model)
    assert ensemble.meta_model is ensemble.clf

    weights = ensemble.get_meta_weights()
    assert set(weights.keys()) == {"vision_cnn", "tabular_mlp", "text_llm", "intercept"}

    # Verifica monotonicidade do meta-classificador LogisticRegression
    low_prob = ensemble.combine_probabilities(0.05, 0.05, 0.05)
    high_prob = ensemble.combine_probabilities(0.95, 0.95, 0.95)
    assert low_prob < 0.25
    assert high_prob > 0.85

    # Testa predict_single completo em domínio suspeito/malicioso de alta entropia sem WHOIS
    domain = "fr7ehgd99x8z7q1.duckdns.org"
    lex = extract_lexical_features(domain)
    dns_feats = default_empty_dns_features()
    dns_feats.update({"A Missing": 1.0, "MX Missing": 1.0, "SOA Missing": 1.0})
    whois_risk = {
        "has_whois": 0.0,
        "lifetime": 0.0,
        "active_time": 0.0,
        "has_country": 1.0,
        "CCR": 0.92,
        "CCA": 0.92,
    }
    builder = FeatureVectorBuilder()
    assembled = builder.assemble(lex, dns_feats, whois_risk)
    prompt = build_structured_prompt(domain, assembled.flat_features)
    gadf = render_gadf_42x42(assembled.scaled_vector_42)

    pred = ensemble.predict_single(
        rgb_tensor_chw=gadf.rgb_tensor_chw,
        scaled_vector_42=assembled.scaled_vector_42,
        structured_prompt=prompt,
        flat_features=assembled.flat_features,
    )
    assert pred.verdict == "malicious"
    assert pred.label_id == 1
    assert pred.score >= 0.5
    assert set(pred.model_scores.keys()) == {"vision_cnn", "tabular_mlp", "text_llm"}


def test_end_to_end_domain_analysis_service_caching_and_audit() -> None:
    async def scenario() -> None:
        repo = InMemoryRepository()
        auth = AuthService(repo=repo)
        keys = ApiKeyService(repo=repo)

        # Cria usuário maior de 18 anos e chave de API
        await auth.signup(
            {
                "username": "analyst_01",
                "first_name": "Marina",
                "last_name": "Rocha",
                "birth_date": "1992-07-14",
                "email": "marina@exemplo.com",
                "password": "StrongPassword!123",
            }
        )
        otp = auth.get_last_otp_for_testing("marina@exemplo.com")
        assert otp is not None
        session = await auth.verify_signup_otp("marina@exemplo.com", otp)
        profile = await auth.authenticate_jwt(session["access_token"])
        created_key = await keys.create_key(profile, name="prod-key")
        auth_ctx = await keys.validate_api_key_secret(created_key["key"])

        dns_feats = default_empty_dns_features()
        dns_feats.update(
            {
                "A Count": 1.0,
                "IP Count": 1.0,
                "NS Count": 2.0,
                "A Missing": 0.0,
                "ASN Count": 1.0,
                "MX Missing": 1.0,
                "A TTL Count": 1.0,
                "A Medium TTL": 60.0,
                "SOA Missing": 0.0,
                "SOA Refresh": 43200.0,
                "SOA Retry": 3600.0,
                "SOA Minimum": 3601.0,
                "SOA Expire Length": 6.0,
                "SOA Serial Length": 10.0,
                "SOA TTL Count": 1.0,
                "SOA Medium TTL": 3601.0,
                "SOA TTL Standard Deviation": 3601.0,
            }
        )
        whois_feats = {
            "has_whois": 0.0,
            "lifetime": 0.0,
            "active_time": 0.0,
            "has_country": 1.0,
            "CCR": 0.863,
            "CCA": 0.863,
        }

        service = DomainAnalysisService(
            repo=repo,
            ensemble=Domain_Ensemble(eager_load=False),
            dns_collector=_MockDnsCollector(dns_feats, ["203.0.113.45"]),  # type: ignore[arg-type]
            whois_collector=_MockWhoisCollector(whois_feats),  # type: ignore[arg-type]
        )

        # 1ª chamada -> cache miss, executa pipeline completo
        res1 = await service.analyze_domain("WWW.fr7ehgd.duckdns.org", auth_ctx=auth_ctx)
        assert res1["domain"] == "fr7ehgd.duckdns.org"
        assert res1["registered_domain"] == "duckdns.org"
        assert res1["cached"] is False
        assert res1["verdict"] in {"malicious", "benign"}
        assert "vision_cnn" in res1["model_scores"]
        assert "tabular_mlp" in res1["model_scores"]
        assert "text_llm" in res1["model_scores"]
        assert res1["artifacts"]["gadf_image_base64"].startswith("data:image/png;base64,")
        assert len(res1["artifacts"]["structured_prompt"].splitlines()) == 7
        assert sum(len(g) for g in res1["features"].values()) == 42

        # 2ª chamada para o mesmo domínio -> cache hit
        res2 = await service.analyze_domain("fr7ehgd.duckdns.org", auth_ctx=auth_ctx)
        assert res2["id"] == res1["id"]
        assert res2["cached"] is True

        # Consulta por ID
        fetched = await service.get_analysis_by_id(res1["id"], auth_ctx=auth_ctx)
        assert fetched["domain"] == "fr7ehgd.duckdns.org"

        # Consulta de ID inexistente -> 404 NotFoundError
        with pytest.raises(NotFoundError):
            await service.get_analysis_by_id("00000000-0000-0000-0000-000000000000", auth_ctx=auth_ctx)

        # URL com protocolo e caminho -> extrai o domínio automaticamente (clean_domain + remove_www_prefix) e bate no cache
        res_url = await service.analyze_domain("https://www.fr7ehgd.duckdns.org/login", auth_ctx=auth_ctx)
        assert res_url["domain"] == "fr7ehgd.duckdns.org"
        assert res_url["cached"] is True

        # Domínio inválido (IP literal) -> 400 InvalidDomainError
        with pytest.raises(InvalidDomainError):
            await service.analyze_domain("192.168.1.1", auth_ctx=auth_ctx)

        # Verifica auditoria em /v1/usage
        usage = await keys.get_usage_summary(profile)
        assert usage["quota"]["used_today"] == 3
        assert len(usage["history"]) == 3

    asyncio.run(scenario())


def test_default_settings_point_to_models_dir_and_load_tabular_hgb() -> None:
    from app.core.config import Settings

    cfg = Settings()
    assert cfg.cnn_checkpoint.is_file()
    assert cfg.mlp_checkpoint.is_file()
    assert cfg.llm_checkpoint.exists()
    assert cfg.tabular_scaler_path.is_file()
    assert cfg.meta_model_path.is_file()

    ensemble = Domain_Ensemble.from_settings(cfg)
    ensemble.load_models()
    assert ensemble.tab_model is not None
    assert hasattr(ensemble.tab_model, "predict_proba")
    weights = ensemble.get_meta_weights()
    assert weights == {
        "vision_cnn": 1.2528,
        "text_llm": 3.6497,
        "tabular_mlp": 2.3501,
        "intercept": -3.5064,
    }


def test_verified_root_subdomains_and_multi_tenant_exclusion() -> None:
    from app.pipeline.constants import is_public_multi_tenant_domain, is_verified_benign_root

    # Abordagem 3: subdomínios corporativos verificados (ex.: gemini.google.com e music.youtube.com)
    assert is_verified_benign_root("gemini.google.com", "google.com") is True
    assert is_verified_benign_root("music.youtube.com", "youtube.com") is True
    assert is_verified_benign_root("portal.mec.gov.br", "mec.gov.br") is True

    # Provedores multi-tenant / DDNS nunca entram na allowlist
    assert is_public_multi_tenant_domain("fr7ehgd.duckdns.org", "duckdns.org") is True
    assert is_verified_benign_root("fr7ehgd.duckdns.org", "duckdns.org") is False
    assert is_verified_benign_root("phishing-login.github.io", "github.io") is False


def test_onnx_runtime_vision_and_bert_inference_sessions() -> None:
    """Valida que cnn_model, llm_model e Domain_Ensemble executam inferência sobre sessões ONNX Runtime."""
    from dataclasses import dataclass

    from app.pipeline.inference.cnn_model import is_onnx_vision_session, predict_cnn_probability
    from app.pipeline.inference.llm_model import is_onnx_llm_session, predict_llm_probability

    @dataclass
    class _FakeOnnxInput:
        name: str

    class _FakeFastViTOnnxSession:
        def get_inputs(self) -> list[_FakeOnnxInput]:
            return [_FakeOnnxInput("pixel_values")]

        def run(self, output_names: object, input_feed: dict[str, object]) -> list[list[list[float]]]:
            assert "pixel_values" in input_feed
            # Logits [benign=-2.0, malicious=2.5] -> P(malicious) ~ 0.989
            return [[[-2.0, 2.5]]]

    class _FakeBertOnnxSession:
        def get_inputs(self) -> list[_FakeOnnxInput]:
            return [
                _FakeOnnxInput("input_ids"),
                _FakeOnnxInput("attention_mask"),
                _FakeOnnxInput("token_type_ids"),
            ]

        def run(self, output_names: object, input_feed: dict[str, object]) -> list[list[list[float]]]:
            assert set(input_feed.keys()) == {"input_ids", "attention_mask", "token_type_ids"}
            # Logits [benign=-1.5, malicious=2.0] -> P(malicious) ~ 0.9707
            return [[[-1.5, 2.0]]]

    def _fake_tokenizer(
        prompt: str,
        truncation: bool = True,
        padding: str = "max_length",
        max_length: int = 200,
        return_tensors: str = "np",
    ) -> dict[str, list[list[int]]]:
        assert isinstance(prompt, str) and len(prompt) > 0
        return {
            "input_ids": [[101, 2023, 102] + [0] * (max_length - 3)],
            "attention_mask": [[1, 1, 1] + [0] * (max_length - 3)],
            "token_type_ids": [[0] * max_length],
        }

    vision_sess = _FakeFastViTOnnxSession()
    bert_sess = _FakeBertOnnxSession()

    assert is_onnx_vision_session(vision_sess) is True
    assert is_onnx_llm_session(bert_sess) is True

    dummy_rgb = [[[0.5 for _ in range(42)] for _ in range(42)] for _ in range(3)]
    p_vis = predict_cnn_probability(vision_sess, dummy_rgb, pos_idx=1)
    assert 0.98 < p_vis < 0.995

    p_llm = predict_llm_probability(bert_sess, _fake_tokenizer, "[name]: test.com", device="cpu")
    assert 0.96 < p_llm < 0.98

    ensemble = Domain_Ensemble(eager_load=False)
    ensemble.vision_model = vision_sess
    ensemble.llm_model = bert_sess
    ensemble.llm_tokenizer = _fake_tokenizer

    domain = "fr7ehgd99x8z7q1.duckdns.org"
    lex = extract_lexical_features(domain)
    dns_feats = default_empty_dns_features()
    dns_feats.update({"A Missing": 1.0, "MX Missing": 1.0, "SOA Missing": 1.0})
    whois_risk = {
        "has_whois": 0.0,
        "lifetime": 0.0,
        "active_time": 0.0,
        "has_country": 1.0,
        "CCR": 0.92,
        "CCA": 0.92,
    }
    assembled = FeatureVectorBuilder().assemble(lex, dns_feats, whois_risk)
    prompt = build_structured_prompt(domain, assembled.flat_features)
    gadf = render_gadf_42x42(assembled.scaled_vector_42)

    pred = ensemble.predict_single(
        rgb_tensor_chw=gadf.rgb_tensor_chw,
        scaled_vector_42=assembled.scaled_vector_42,
        structured_prompt=prompt,
        flat_features=assembled.flat_features,
    )
    assert pred.verdict == "malicious"
    assert pred.model_scores["vision_cnn"] == round(p_vis, 4)
    assert pred.model_scores["text_llm"] == round(p_llm, 4)



