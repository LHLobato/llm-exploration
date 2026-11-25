import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AuthProvider, useAuth } from './auth/AuthContext';
import { DashboardLayout } from './components/DashboardLayout';
import { AnalyzePage } from './pages/AnalyzePage';
import { DashboardPage } from './pages/DashboardPage';
import { DocsPage } from './pages/DocsPage';
import { ForgotPasswordPage } from './pages/ForgotPasswordPage';
import { LoginPage } from './pages/LoginPage';
import { SignupPage } from './pages/SignupPage';
import { UsagePage } from './pages/UsagePage';

const ProtectedRoute: React.FC<{ children: React.ReactElement }> = ({ children }) => {
  const { accessToken, loading } = useAuth();
  if (loading) {
    return (
      <div className="auth-shell">
        <div className="mono" style={{ color: 'var(--green-400)' }}>
          Validando sessão JWT...
        </div>
      </div>
    );
  }
  if (!accessToken) {
    return <Navigate to="/login" replace />;
  }
  return children;
};

const PublicOnlyRoute: React.FC<{ children: React.ReactElement }> = ({ children }) => {
  const { accessToken, loading } = useAuth();
  if (loading) return null;
  if (accessToken) {
    return <Navigate to="/analyze" replace />;
  }
  return children;
};

export const App: React.FC = () => {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Routes>
          <Route
            path="/login"
            element={
              <PublicOnlyRoute>
                <LoginPage />
              </PublicOnlyRoute>
            }
          />
          <Route
            path="/signup"
            element={
              <PublicOnlyRoute>
                <SignupPage />
              </PublicOnlyRoute>
            }
          />
          <Route path="/forgot-password" element={<ForgotPasswordPage />} />

          <Route
            element={
              <ProtectedRoute>
                <DashboardLayout />
              </ProtectedRoute>
            }
          >
            <Route path="/analyze" element={<AnalyzePage />} />
            <Route path="/dashboard" element={<DashboardPage />} />
            <Route path="/usage" element={<UsagePage />} />
            <Route path="/docs" element={<DocsPage />} />
          </Route>

          <Route path="*" element={<Navigate to="/analyze" replace />} />
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  );
};
