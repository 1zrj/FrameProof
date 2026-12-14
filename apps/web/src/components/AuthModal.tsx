"use client";

import { useEffect, useState } from "react";
import { Loader2, Lock, ShieldCheck, User as UserIcon, X } from "lucide-react";

import { ApiError, api, saveAuthSession } from "@/lib/api";
import type { UserOut } from "@/lib/types";

interface AuthModalProps {
  open: boolean;
  onClose: () => void;
  onAuthenticated: (user: UserOut) => void;
}

export function AuthModal({ open, onClose, onAuthenticated }: AuthModalProps) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [nickname, setNickname] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hint, setHint] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !loading) onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, loading, onClose]);

  if (!open) return null;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (loading) return;
    setError(null);
    setHint(null);
    setLoading(true);
    try {
      if (mode === "register") {
        await api.register(username.trim(), password, nickname.trim());
        setMode("login");
        setHint("注册成功！请直接点击登录进入工作台。");
      } else {
        const res = await api.login(username.trim(), password);
        saveAuthSession(res.token, res.user);
        onAuthenticated(res.user);
        onClose();
      }
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError("请求失败，请稍后重试。");
      }
    } finally {
      setLoading(false);
    }
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="auth-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
    >
      <div className="relative w-full max-w-md rounded-2xl border border-border bg-surface p-6 shadow-2xl">
        <button
          type="button"
          onClick={onClose}
          disabled={loading}
          aria-label="关闭登录弹窗"
          className="absolute top-4 right-4 rounded-lg p-1.5 text-text-muted transition hover:bg-surface-2 hover:text-text"
        >
          <X className="h-4 w-4" />
        </button>

        <div className="mb-6 flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent/15 text-accent">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <h2 id="auth-modal-title" className="text-lg font-semibold text-text">
              {mode === "login" ? "登录 FrameProof" : "创建新账号"}
            </h2>
            <p className="text-xs text-text-muted">
              {mode === "login"
                ? "使用 Argon2id 加密会话，所有视频与分析任务按账号严格隔离"
                : "用户名 3-32 位字母/数字/下划线，密码至少 8 位"}
            </p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <label className="block">
            <span className="mb-1.5 block text-xs font-medium text-text-muted">用户名</span>
            <div className="relative">
              <UserIcon className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-text-muted" />
              <input
                type="text"
                required
                minLength={3}
                maxLength={32}
                pattern="^[A-Za-z0-9_]{3,32}$"
                autoComplete="username"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="例如 alice_dev"
                className="w-full rounded-xl border border-border-input bg-bg py-2.5 pr-3 pl-9 text-sm text-text placeholder:text-text-muted/60 focus:border-accent"
              />
            </div>
          </label>

          {mode === "register" && (
            <label className="block">
              <span className="mb-1.5 block text-xs font-medium text-text-muted">
                昵称（可选）
              </span>
              <input
                type="text"
                maxLength={50}
                value={nickname}
                onChange={(e) => setNickname(e.target.value)}
                placeholder="展示在顶栏的名称"
                className="w-full rounded-xl border border-border-input bg-bg px-3 py-2.5 text-sm text-text placeholder:text-text-muted/60 focus:border-accent"
              />
            </label>
          )}

          <label className="block">
            <span className="mb-1.5 block text-xs font-medium text-text-muted">密码</span>
            <div className="relative">
              <Lock className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-text-muted" />
              <input
                type="password"
                required
                minLength={mode === "register" ? 8 : 1}
                maxLength={128}
                autoComplete={mode === "login" ? "current-password" : "new-password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="至少 8 位字符"
                className="w-full rounded-xl border border-border-input bg-bg py-2.5 pr-3 pl-9 text-sm text-text placeholder:text-text-muted/60 focus:border-accent"
              />
            </div>
          </label>

          {hint && (
            <div className="rounded-xl border border-success/40 bg-success/10 px-3 py-2 text-xs text-success">
              {hint}
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="rounded-xl border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-danger"
            >
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-accent px-4 py-2.5 text-sm font-semibold text-on-accent transition hover:brightness-110 disabled:opacity-60"
          >
            {loading && <Loader2 className="h-4 w-4 animate-spin" />}
            {mode === "login" ? "登录工作台" : "完成注册"}
          </button>
        </form>

        <div className="mt-5 border-t border-border pt-4 text-center text-xs text-text-muted">
          {mode === "login" ? (
            <>
              还没有账号？{" "}
              <button
                type="button"
                onClick={() => {
                  setMode("register");
                  setError(null);
                  setHint(null);
                }}
                className="font-medium text-accent hover:underline"
              >
                立即注册
              </button>
            </>
          ) : (
            <>
              已有账号？{" "}
              <button
                type="button"
                onClick={() => {
                  setMode("login");
                  setError(null);
                  setHint(null);
                }}
                className="font-medium text-accent hover:underline"
              >
                返回登录
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
