import React, { useState } from 'react';
import {
  Activity,
  AlertCircle,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Database,
  Eye,
  FileText,
  Maximize2,
  Minimize2,
  ShieldAlert,
} from 'lucide-react';
import type { DomainAnalysisResponse } from '../api/types';
import { formatDateTime, formatPredictionLabel } from '../lib/validators';

interface DomainResultViewProps {
  result: DomainAnalysisResponse;
}

type FeatureTabKey = 'lexical' | 'dns' | 'ttl' | 'soa' | 'whois' | 'evidence';

export const DomainResultView: React.FC<DomainResultViewProps> = ({ result }) => {
  const [activeTab, setActiveTab] = useState<FeatureTabKey>('lexical');
  const [zoomGadf, setZoomGadf] = useState(false);
  const [copiedPrompt, setCopiedPrompt] = useState(false);

  const isMalicious = result.verdict === 'malicious';
  const pct = (result.score * 100).toFixed(2);
  const radius = 50;
  const circumference = 2 * Math.PI * radius;
  const strokeOffset = circumference * (1 - Math.max(0, Math.min(1, result.score)));

  const copyPrompt = async () => {
    try {
      await navigator.clipboard.writeText(result.artifacts.structured_prompt);
      setCopiedPrompt(true);
      setTimeout(() => setCopiedPrompt(false), 2000);
    } catch {
      setCopiedPrompt(false);
    }
  };

  const renderKeyValueTable = (entries: Record<string, number> | undefined) => {
    const items = Object.entries(entries || {});
    return (
      <div style={{ overflowX: 'auto' }}>
        <table className="data-table">
          <thead>
            <tr>
              <th>Atributo</th>
              <th>Valor Extraído</th>
            </tr>
          </thead>
          <tbody>
            {items.map(([k, v]) => (
              <tr key={k}>
                <td className="mono">{k}</td>
                <td className="mono" style={{ color: 'var(--green-400)' }}>
                  {typeof v === 'number' ? v : String(v)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  };

  const modalities = [
    {
      key: 'vision_cnn',
      title: 'Análise Visual — FastViT',
      arch: 'Representação Visual GADF',
      prob: result.model_scores.vision_cnn,
      weight: result.meta_weights.vision_cnn,
      icon: <Eye size={17} />,
    },
    {
      key: 'tabular_mlp',
      title: 'Análise Tabular — XGBoost',
      arch: 'Indicadores Léxicos, DNS, WHOIS e Risco',
      prob: result.model_scores.tabular_mlp,
      weight: result.meta_weights.tabular_mlp,
      icon: <Database size={17} />,
    },
    {
      key: 'text_llm',
      title: 'Análise Textual — BERT-Base',
      arch: 'Representação Semântica Estruturada',
      prob: result.model_scores.text_llm,
      weight: result.meta_weights.text_llm,
      icon: <FileText size={17} />,
    },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {/* Painel 1 — Predição Final */}
      <div className={`card ${isMalicious ? 'card-red' : 'card-green'}`}>
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 20,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 22, flexWrap: 'wrap' }}>
            {/* Gauge SVG */}
            <div style={{ position: 'relative', width: 124, height: 124 }}>
              <svg width="124" height="124" style={{ transform: 'rotate(-90deg)' }}>
                <circle
                  cx="62"
                  cy="62"
                  r={radius}
                  stroke="var(--bg-track)"
                  strokeWidth="10"
                  fill="transparent"
                />
                <circle
                  cx="62"
                  cy="62"
                  r={radius}
                  stroke={isMalicious ? 'var(--red-500)' : 'var(--green-500)'}
                  strokeWidth="10"
                  strokeDasharray={circumference}
                  strokeDashoffset={strokeOffset}
                  strokeLinecap="round"
                  fill="transparent"
                />
              </svg>
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                <span
                  className="mono"
                  style={{
                    fontSize: 19,
                    fontWeight: 800,
                    color: isMalicious ? 'var(--red-400)' : 'var(--green-400)',
                  }}
                >
                  {pct}%
                </span>
                <span style={{ fontSize: 10.5, color: 'var(--text-secondary)' }}>Score Final</span>
              </div>
            </div>

            <div>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 6 }}>
                PREDIÇÃO FINAL DO DOMÍNIO
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 8 }}>
                <span
                  className={`badge ${isMalicious ? 'badge-red' : 'badge-green'}`}
                  style={{ fontSize: 15, padding: '6px 14px' }}
                >
                  {isMalicious ? <ShieldAlert size={17} /> : <CheckCircle2 size={17} />}
                  Predição: {formatPredictionLabel(result.verdict)}
                </span>
                <span className="badge badge-dark mono">
                  Limiar: {(result.threshold * 100).toFixed(0)}%
                </span>
                <span className="badge badge-dark">
                  {result.cached ? 'CACHE HIT' : 'TEMPO REAL'}
                </span>
              </div>
              <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
                {result.domain}
              </div>
              <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 4 }}>
                Domínio Registrável: <span className="mono">{result.registered_domain}</span> ·
                Latência: <span className="mono">{result.latency_ms} ms</span> · Analisado em:{' '}
                {formatDateTime(result.analyzed_at)}
              </div>
            </div>
          </div>

          <div style={{ textAlign: 'right', fontSize: 12, color: 'var(--text-secondary)' }}>
            <div>
              ID: <span className="mono">{result.id.slice(0, 12)}...</span>
            </div>
          </div>
        </div>

        {(result.partial || (result.evidence.notes && result.evidence.notes.length > 0)) && (
          <div
            className={`alert ${result.partial ? 'alert-red' : 'alert-green'}`}
            style={{ marginTop: 16, marginBottom: 0 }}
          >
            <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong>Notas de Coleta e Reputação:</strong>{' '}
              {(result.evidence.notes || []).join(' · ') || 'Coleta parcial por timeout externo'}
            </div>
          </div>
        )}
      </div>

      {/* Painel 2 — Scores dos Modelos */}
      <div className="grid-3">
        {modalities.map((m) => {
          const mMal = m.prob >= result.threshold;
          return (
            <div key={m.key} className="card">
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  marginBottom: 8,
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 8,
                    fontWeight: 600,
                    fontSize: 14,
                  }}
                >
                  <span style={{ color: mMal ? 'var(--red-400)' : 'var(--green-400)' }}>
                    {m.icon}
                  </span>
                  {m.title}
                </div>
                <span
                  className="mono"
                  style={{
                    fontWeight: 700,
                    fontSize: 15,
                    color: mMal ? 'var(--red-400)' : 'var(--green-400)',
                  }}
                >
                  {(m.prob * 100).toFixed(2)}%
                </span>
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 10 }}>
                {m.arch}
              </div>
              <div className="progress-track">
                <div
                  className={mMal ? 'progress-fill-red' : 'progress-fill-green'}
                  style={{ width: `${Math.min(100, Math.max(2, m.prob * 100))}%` }}
                />
              </div>
              <div
                style={{
                  marginTop: 10,
                  fontSize: 12,
                  color: 'var(--text-secondary)',
                  display: 'flex',
                  justifyContent: 'space-between',
                }}
              >
                <span>Probabilidade Malicioso</span>
                <span className="mono">Peso: {m.weight}</span>
              </div>
            </div>
          );
        })}
      </div>

      {/* Painel 3 — Artefatos (Imagem GADF em Gray-Scale & Prompt Enriquecido) */}
      <div className="grid-2">
        <div className="card">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              marginBottom: 12,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600 }}>
              <Cpu size={17} color="var(--green-400)" />
              Imagem GADF
            </div>
            <button
              type="button"
              onClick={() => setZoomGadf((z) => !z)}
              className="btn btn-ghost"
              style={{ padding: '5px 10px', fontSize: 12 }}
            >
              {zoomGadf ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
              {zoomGadf ? 'Reduzir' : 'Ampliar'}
            </button>
          </div>
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              background: 'var(--bg-code)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 10,
              padding: 16,
              minHeight: 190,
            }}
          >
            {result.artifacts.gadf_image_base64 ? (
              <img
                src={result.artifacts.gadf_image_base64}
                alt={`GADF para ${result.domain}`}
                style={{
                  width: zoomGadf ? 252 : 148,
                  height: zoomGadf ? 252 : 148,
                  imageRendering: 'pixelated',
                  filter: 'grayscale(100%)',
                  borderRadius: 6,
                  border: '1px solid var(--border-strong)',
                  transition: 'all 0.2s ease',
                }}
              />
            ) : (
              <span style={{ color: 'var(--text-muted)', fontSize: 13 }}>
                Imagem GADF indisponível
              </span>
            )}
            <span style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 10 }}>
              Gramian Angular Difference Field (Gray-Scale)
            </span>
          </div>
        </div>

        <div className="card">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              marginBottom: 12,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600 }}>
              <Activity size={17} color="var(--green-400)" />
              Prompt Enriquecido
            </div>
            <button
              type="button"
              onClick={copyPrompt}
              className="btn btn-ghost"
              style={{ padding: '5px 10px', fontSize: 12 }}
            >
              {copiedPrompt ? <Check size={14} color="var(--green-400)" /> : <Copy size={14} />}
              {copiedPrompt ? 'Copiado' : 'Copiar'}
            </button>
          </div>
          <pre className="code-block" style={{ minHeight: 190 }}>
            {result.artifacts.structured_prompt}
          </pre>
        </div>
      </div>

      {/* Painel 4 — Explorador dos atributos */}
      <div className="card">
        <h3 style={{ marginTop: 0, marginBottom: 12, fontSize: 15 }}>
          Explorador dos atributos
        </h3>
        <div className="tabs-bar" role="tablist">
          <button
            type="button"
            className={`tab-btn ${activeTab === 'lexical' ? 'active' : ''}`}
            onClick={() => setActiveTab('lexical')}
          >
            1. Léxicos
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'dns' ? 'active' : ''}`}
            onClick={() => setActiveTab('dns')}
          >
            2. Contagens &amp; Flags DNS
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'ttl' ? 'active' : ''}`}
            onClick={() => setActiveTab('ttl')}
          >
            3. Estatísticas TTL
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'soa' ? 'active' : ''}`}
            onClick={() => setActiveTab('soa')}
          >
            4. Parâmetros SOA
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'whois' ? 'active' : ''}`}
            onClick={() => setActiveTab('whois')}
          >
            5. WHOIS &amp; Risco CCR/CCA
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'evidence' ? 'active' : ''}`}
            onClick={() => setActiveTab('evidence')}
          >
            6. Evidências Brutas
          </button>
        </div>

        {activeTab === 'lexical' && renderKeyValueTable(result.features.lexical)}
        {activeTab === 'dns' && renderKeyValueTable(result.features.dns_counts_and_flags)}
        {activeTab === 'ttl' && renderKeyValueTable(result.features.ttl_stats)}
        {activeTab === 'soa' && renderKeyValueTable(result.features.soa_params)}
        {activeTab === 'whois' && renderKeyValueTable(result.features.whois_and_risk)}
        {activeTab === 'evidence' && (
          <pre className="code-block">{JSON.stringify(result.evidence, null, 2)}</pre>
        )}
      </div>
    </div>
  );
};
