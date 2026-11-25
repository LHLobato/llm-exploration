import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  KeyRound,
  Plus,
  RefreshCw,
  ShieldAlert,
  Trash2,
  User,
} from 'lucide-react';
import { keysApi } from '../api/client';
import type { ApiKeyMetadata, CreatedKeyResponse } from '../api/types';
import { useAuth } from '../auth/AuthContext';
import { KeyOnceModal } from '../components/KeyOnceModal';
import { formatDateTime } from '../lib/validators';

export const DashboardPage: React.FC = () => {
  const { me, refreshMe, setSessionApiKey } = useAuth();
  const [keysList, setKeysList] = useState<ApiKeyMetadata[]>([]);
  const [keyName, setKeyName] = useState('chave-principal');
  const [createdSecret, setCreatedSecret] = useState<CreatedKeyResponse | null>(null);
  const [confirmRevokeId, setConfirmRevokeId] = useState<string | null>(null);
  const [revokeConfirmText, setRevokeConfirmText] = useState('');
  const [loadingAction, setLoadingAction] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadKeys = useCallback(async () => {
    try {
      const res = await keysApi.listKeys();
      setKeysList(res.items);
    } catch {
      // silencioso
    }
  }, []);

  useEffect(() => {
    loadKeys();
  }, [loadKeys]);

  const handleCreateKey = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoadingAction(true);
    try {
      const created = await keysApi.createKey(keyName.trim() || 'default');
      setCreatedSecret(created);
      await refreshMe();
      await loadKeys();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erro ao gerar chave de API.');
    } finally {
      setLoadingAction(false);
    }
  };

  const handleRotateKey = async (keyId: string, currentName: string) => {
    setError(null);
    setLoadingAction(true);
    try {
      const rotated = await keysApi.rotateKey(keyId, currentName);
      setCreatedSecret(rotated);
      await refreshMe();
      await loadKeys();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erro ao rotacionar chave.');
    } finally {
      setLoadingAction(false);
    }
  };

  const handleRevokeKey = async () => {
    if (!confirmRevokeId || revokeConfirmText.trim().toUpperCase() !== 'REVOGAR') return;
    setError(null);
    setLoadingAction(true);
    try {
      await keysApi.revokeKey(confirmRevokeId);
      setSessionApiKey('');
      setConfirmRevokeId(null);
      setRevokeConfirmText('');
      await refreshMe();
      await loadKeys();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erro ao revogar chave.');
    } finally {
      setLoadingAction(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div>
        <h1 style={{ margin: 0, fontSize: 22 }}>Painel &amp; Gestão de Chaves de API</h1>
        <p style={{ margin: '4px 0 0', fontSize: 13.5, color: 'var(--text-secondary)' }}>
          Gerencie suas credenciais <code className="mono">HMAC-SHA256</code> e seu perfil autenticado via JWT.
        </p>
      </div>

      {error && (
        <div className="alert alert-red">
          <AlertCircle size={17} style={{ flexShrink: 0, marginTop: 1 }} />
          <span>{error}</span>
        </div>
      )}

      <div className="grid-2">
        {/* Card Perfil */}
        <div className="card">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14 }}>
            <User size={19} color="var(--green-400)" />
            <h2 style={{ margin: 0, fontSize: 16 }}>Perfil Autenticado</h2>
          </div>
          <div style={{ display: 'grid', gap: 10, fontSize: 13.5 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Nome Completo:</span>
              <strong>{me?.full_name}</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Username:</span>
              <span className="mono">{me?.username}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-secondary)' }}>E-mail:</span>
              <span className="mono">{me?.email}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Data de Nascimento:</span>
              <span className="mono">{me?.birth_date}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Elegibilidade (18+):</span>
              {me?.is_adult ? (
                <span className="badge badge-green">
                  <CheckCircle2 size={13} /> Habilitado
                </span>
              ) : (
                <span className="badge badge-red">
                  <ShieldAlert size={13} /> Restrito (&lt; 18 anos)
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Card Estado da Chave de API */}
        <div className={`card ${me?.key_status === 'active' ? 'card-green' : 'card-red'}`}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14 }}>
            <KeyRound
              size={19}
              color={me?.key_status === 'active' ? 'var(--green-400)' : 'var(--red-400)'}
            />
            <h2 style={{ margin: 0, fontSize: 16 }}>Chave de API Ativa</h2>
          </div>

          {me?.key_status === 'age_restricted' && (
            <div className="alert alert-red" style={{ marginBottom: 0 }}>
              <ShieldAlert size={18} style={{ flexShrink: 0 }} />
              <span>
                A disponibilização de chaves de API e consultas de domínios é restrita a usuários
                maiores de 18 anos.
              </span>
            </div>
          )}

          {me?.key_status === 'active' && me.api_key && (
            <div>
              <div style={{ display: 'grid', gap: 9, fontSize: 13.5, marginBottom: 18 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Identificador:</span>
                  <strong>{me.api_key.name}</strong>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Prefixo Público:</span>
                  <span className="badge badge-green mono">{me.api_key.key_prefix}...</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Criada em:</span>
                  <span className="mono">{formatDateTime(me.api_key.created_at)}</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Último Uso:</span>
                  <span className="mono">{formatDateTime(me.api_key.last_used_at)}</span>
                </div>
              </div>

              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                <button
                  type="button"
                  disabled={loadingAction}
                  onClick={() => handleRotateKey(me.api_key!.id, me.api_key!.name)}
                  className="btn btn-green"
                >
                  <RefreshCw size={15} />
                  Rotacionar Chave
                </button>
                <button
                  type="button"
                  disabled={loadingAction}
                  onClick={() => setConfirmRevokeId(me.api_key!.id)}
                  className="btn btn-red"
                >
                  <Trash2 size={15} />
                  Revogar Chave
                </button>
              </div>
            </div>
          )}

          {(me?.key_status === 'none' || me?.key_status === 'revoked') && (
            <form onSubmit={handleCreateKey}>
              <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginTop: 0 }}>
                {me.key_status === 'revoked'
                  ? 'Sua chave anterior foi revogada. Gere uma nova chave para realizar análises.'
                  : 'Você ainda não possui uma chave ativa. Gere uma chave para habilitar o analisador.'}
              </p>
              <div className="field">
                <label>Nome de Identificação da Chave</label>
                <input
                  type="text"
                  required
                  className="input mono"
                  value={keyName}
                  onChange={(e) => setKeyName(e.target.value)}
                  placeholder="chave-producao"
                />
              </div>
              <button type="submit" disabled={loadingAction} className="btn btn-green">
                <Plus size={16} />
                {loadingAction ? 'Gerando...' : 'Gerar Chave de API'}
              </button>
            </form>
          )}
        </div>
      </div>

      {/* Tabela de Histórico de Chaves */}
      <div className="card">
        <h3 style={{ marginTop: 0, marginBottom: 14, fontSize: 15.5 }}>
          Histórico de Chaves da Conta (<code className="mono">GET /v1/keys</code>)
        </h3>
        {keysList.length === 0 ? (
          <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
            Nenhuma chave emitida até o momento.
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Nome</th>
                  <th>Prefixo</th>
                  <th>Status</th>
                  <th>Criada em</th>
                  <th>Último Uso</th>
                  <th>Revogada em</th>
                </tr>
              </thead>
              <tbody>
                {keysList.map((k) => (
                  <tr key={k.id}>
                    <td>{k.name}</td>
                    <td className="mono">{k.key_prefix}...</td>
                    <td>
                      <span
                        className={`badge ${k.status === 'active' ? 'badge-green' : 'badge-red'}`}
                      >
                        {k.status === 'active' ? 'ATIVA' : 'REVOGADA'}
                      </span>
                    </td>
                    <td className="mono">{formatDateTime(k.created_at)}</td>
                    <td className="mono">{formatDateTime(k.last_used_at)}</td>
                    <td className="mono">{formatDateTime(k.revoked_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Modal Exibição Única */}
      {createdSecret && (
        <KeyOnceModal
          createdKey={createdSecret}
          onConfirmClose={(keepInMemory) => {
            if (keepInMemory) {
              setSessionApiKey(createdSecret.key);
            }
            setCreatedSecret(null);
          }}
        />
      )}

      {/* Modal Confirmação de Revogação */}
      {confirmRevokeId && (
        <div className="modal-backdrop" role="dialog" aria-modal="true">
          <div className="modal-box card-red">
            <h3 style={{ marginTop: 0, color: 'var(--red-400)' }}>Revogar Chave de API</h3>
            <p style={{ fontSize: 13.5, color: 'var(--text-secondary)' }}>
              Esta ação é irreversível e interromperá imediatamente todas as integrações que utilizam
              esta chave. Digite <strong className="mono">REVOGAR</strong> abaixo para confirmar:
            </p>
            <input
              type="text"
              className="input mono"
              placeholder="REVOGAR"
              value={revokeConfirmText}
              onChange={(e) => setRevokeConfirmText(e.target.value)}
            />
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10, marginTop: 18 }}>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => {
                  setConfirmRevokeId(null);
                  setRevokeConfirmText('');
                }}
              >
                Cancelar
              </button>
              <button
                type="button"
                disabled={revokeConfirmText.trim().toUpperCase() !== 'REVOGAR' || loadingAction}
                onClick={handleRevokeKey}
                className="btn btn-red"
              >
                Confirmar Revogação
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
