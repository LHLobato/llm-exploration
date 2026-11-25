import React from 'react';
import { NavLink, Outlet, useNavigate } from 'react-router-dom';
import {
  Activity,
  BookOpen,
  KeyRound,
  LayoutDashboard,
  LogOut,
  Moon,
  Search,
  Shield,
  ShieldAlert,
  Sun,
} from 'lucide-react';
import { useAuth } from '../auth/AuthContext';

export const DashboardLayout: React.FC = () => {
  const { me, logout, theme, toggleTheme } = useAuth();
  const navigate = useNavigate();

  const handleLogout = async () => {
    await logout();
    navigate('/login');
  };

  const renderKeyStatusBadge = () => {
    if (!me) return null;
    if (me.key_status === 'active' && me.key_prefix) {
      return (
        <span className="badge badge-green mono">
          <KeyRound size={13} />
          Chave Ativa: {me.key_prefix}...
        </span>
      );
    }
    if (me.key_status === 'age_restricted') {
      return (
        <span className="badge badge-red">
          <ShieldAlert size={13} />
          Restrito (&lt; 18 anos)
        </span>
      );
    }
    if (me.key_status === 'revoked') {
      return (
        <button
          type="button"
          onClick={() => navigate('/dashboard')}
          className="badge badge-red"
          style={{ cursor: 'pointer' }}
        >
          <ShieldAlert size={13} />
          Chave Revogada — Gerar Nova
        </button>
      );
    }
    return (
      <button
        type="button"
        onClick={() => navigate('/dashboard')}
        className="badge badge-red"
        style={{ cursor: 'pointer' }}
      >
        <KeyRound size={13} />
        Sem Chave Ativa — Gerar Agora
      </button>
    );
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              padding: '6px 10px 22px',
              borderBottom: '1px solid var(--border-subtle)',
              marginBottom: 18,
            }}
          >
            <div
              style={{
                width: 34,
                height: 34,
                borderRadius: 9,
                background: 'var(--green-bg)',
                border: '1px solid var(--green-border)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <Shield size={19} color="var(--green-400)" />
            </div>
            <div>
              <div style={{ fontWeight: 800, fontSize: 15, letterSpacing: '-0.01em' }}>
                DOMAIN SCANNER
              </div>
              <div style={{ fontSize: 11, color: 'var(--green-400)' }} className="mono">
                Threat Intelligence
              </div>
            </div>
          </div>

          <nav>
            <NavLink
              to="/analyze"
              className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
            >
              <Search size={17} />
              Analisador de Domínio
            </NavLink>
            <NavLink
              to="/dashboard"
              className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
            >
              <LayoutDashboard size={17} />
              Painel &amp; Chave de API
            </NavLink>
            <NavLink
              to="/usage"
              className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
            >
              <Activity size={17} />
              Histórico &amp; Cotas
            </NavLink>
            <NavLink
              to="/docs"
              className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
            >
              <BookOpen size={17} />
              Documentação &amp; Arquitetura
            </NavLink>
          </nav>
        </div>

        <div
          style={{
            borderTop: '1px solid var(--border-subtle)',
            paddingTop: 14,
            fontSize: 12,
            color: 'var(--text-secondary)',
          }}
        >
          <div style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
            {me?.full_name || me?.username}
          </div>
          <div className="mono" style={{ fontSize: 11.5, marginTop: 2, wordBreak: 'break-all' }}>
            {me?.email}
          </div>
          <button
            type="button"
            onClick={handleLogout}
            className="btn btn-red"
            style={{ width: '100%', marginTop: 12, padding: '8px 12px', fontSize: 13 }}
          >
            <LogOut size={15} />
            Encerrar Sessão
          </button>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            {renderKeyStatusBadge()}
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12, fontSize: 12.5 }}>
            <button
              type="button"
              onClick={toggleTheme}
              className="btn btn-ghost"
              style={{ padding: '6px 12px', fontSize: 12.5 }}
              title="Alternar Modo Claro / Escuro"
            >
              {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
              {theme === 'dark' ? 'Modo Claro' : 'Modo Escuro'}
            </button>
            <span style={{ color: 'var(--text-secondary)' }}>Sessão JWT:</span>
            <span className="badge badge-green mono">Bearer Ativo</span>
          </div>
        </header>

        <main className="page-content">
          <Outlet />
        </main>
      </div>
    </div>
  );
};
