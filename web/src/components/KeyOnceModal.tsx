import React, { useEffect, useState } from 'react';
import { AlertTriangle, Check, Copy, KeyRound, ShieldCheck } from 'lucide-react';
import type { CreatedKeyResponse } from '../api/types';

interface KeyOnceModalProps {
  createdKey: CreatedKeyResponse;
  onConfirmClose: (keepInMemoryForSession: boolean) => void;
}

export const KeyOnceModal: React.FC<KeyOnceModalProps> = ({ createdKey, onConfirmClose }) => {
  const [copied, setCopied] = useState(false);
  const [confirmedSaved, setConfirmedSaved] = useState(false);
  const [keepInSession, setKeepInSession] = useState(true);

  useEffect(() => {
    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', handler);
    return () => window.removeEventListener('beforeunload', handler);
  }, []);

  const copyToClipboard = async () => {
    try {
      await navigator.clipboard.writeText(createdKey.key);
      setCopied(true);
      setTimeout(() => setCopied(false), 2500);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true">
      <div className="modal-box card-green">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14 }}>
          <KeyRound size={22} color="var(--green-400)" />
          <h2 style={{ margin: 0, fontSize: 19 }}>Chave de API Gerada (Exibição Única)</h2>
        </div>

        <div className="alert alert-red">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Atenção crítica:</strong> Guarde esta chave agora em local seguro. Apenas o resumo
            criptográfico (<code className="mono">HMAC-SHA256</code>) foi salvo no banco de dados e{' '}
            <strong>não será possível exibi-la novamente</strong> após fechar esta janela.
          </div>
        </div>

        <div className="field">
          <label>Segredo Completo da Chave ({createdKey.name})</label>
          <div style={{ display: 'flex', gap: 8 }}>
            <input
              type="text"
              readOnly
              value={createdKey.key}
              className="input mono"
              style={{ color: 'var(--green-400)', fontWeight: 600 }}
              onClick={(e) => (e.target as HTMLInputElement).select()}
            />
            <button type="button" onClick={copyToClipboard} className="btn btn-green">
              {copied ? <Check size={16} /> : <Copy size={16} />}
              {copied ? 'Copiado!' : 'Copiar'}
            </button>
          </div>
        </div>

        <label
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 10,
            fontSize: 13,
            color: 'var(--text-secondary)',
            marginBottom: 12,
            cursor: 'pointer',
          }}
        >
          <input
            type="checkbox"
            checked={keepInSession}
            onChange={(e) => setKeepInSession(e.target.checked)}
          />
          Manter chave em memória RAM nesta aba para preenchimento rápido de <code className="mono">X-API-Key</code>
        </label>

        <label
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 10,
            fontSize: 13.5,
            color: 'var(--text-primary)',
            padding: '10px 12px',
            background: '#0d0d0d',
            border: '1px solid var(--border-strong)',
            borderRadius: 8,
            marginBottom: 20,
            cursor: 'pointer',
          }}
        >
          <input
            type="checkbox"
            checked={confirmedSaved}
            onChange={(e) => setConfirmedSaved(e.target.checked)}
          />
          Confirmo que copiei e armazenei minha chave de API em local seguro.
        </label>

        <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
          <button
            type="button"
            disabled={!confirmedSaved}
            onClick={() => onConfirmClose(keepInSession)}
            className="btn btn-green"
          >
            <ShieldCheck size={17} />
            Concluir e Fechar
          </button>
        </div>
      </div>
    </div>
  );
};
