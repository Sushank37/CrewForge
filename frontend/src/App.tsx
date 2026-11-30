import React, { useCallback, useEffect, useState } from "react";
import { api, setSessionToken } from "./api";
import { AuthPage } from "./components/AuthPage";
import { CharacterGallery } from "./components/CharacterGallery";
import { Brand } from "./components/Brand";
import { ConnectPage } from "./components/ConnectPage";
import { ChatView } from "./components/ChatView";
import { InterfaceIcon } from "./components/InterfaceIcon";
import { McpView } from "./components/McpView";
import { MissionControlView } from "./components/MissionControlView";
import { GuestExperience, PublicLanding } from "./components/PublicExperience";
import { SettingsView } from "./components/SettingsView";
import type { AppView, AuthMeResponse, ChatSummary, ThemeMode } from "./types";

function isConnectRoute() {
  return /^\/connect\/?$/.test(window.location.pathname) || window.location.hash === "#judge-connect";
}

export const App: React.FC = () => {
  const [view, setView] = useState<AppView>("chat");
  const [theme, setTheme] = useState<ThemeMode>("dark");
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);
  const [chats, setChats] = useState<ChatSummary[]>([]);
  const [activeChatId, setActiveChatId] = useState<string | null>(null);
  const [inspectRunId, setInspectRunId] = useState<string | null>(null);
  const [authInfo, setAuthInfo] = useState<AuthMeResponse | null>(null);
  const [showSignIn, setShowSignIn] = useState<boolean>(false);
  const [guestOpen, setGuestOpen] = useState(() => window.history.state?.crewforgeGuest === true);
  const [connectOpen, setConnectOpen] = useState(isConnectRoute);
  const [navigationCollapsed, setNavigationCollapsed] = useState(false);
  const [navigationOpen, setNavigationOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState<boolean>(false);

  const resetAccountState = useCallback(() => {
    setChats([]);
    setActiveChatId(null);
    setInspectRunId(null);
    setView("chat");
    setProfileOpen(false);
    setNavigationOpen(false);
    setSessionToken(null);
  }, []);

  const loadChats = useCallback(async () => {
    try {
      const res = await api.listChats();
      setChats(res.chats);
      if (res.chats.length === 0) {
        const created = await api.createChat("New Chat");
        setChats([created]);
        setActiveChatId(created.chat_id);
      } else {
        setActiveChatId((prev) =>
          prev && res.chats.some((c) => c.chat_id === prev) ? prev
            : res.chats.find((c) => c.chat_id === sessionStorage.getItem("crewforge.private.chat"))?.chat_id
              ?? res.chats[0].chat_id
        );
      }
    } catch {
      /* unauthenticated or backend starting */
    }
  }, []);

  const refreshAuthAndChats = useCallback(async () => {
    try {
      const me = await api.authMe();
      setAuthInfo((prev) => {
        if (prev?.user_id && prev.user_id !== me.user_id) {
          resetAccountState();
        }
        return me;
      });
      if (me.authenticated || !me.auth_required) {
        setShowSignIn(false);
        await loadChats();
      }
    } catch {
      /* backend starting */
    }
  }, [loadChats, resetAccountState]);

  useEffect(() => {
    void refreshAuthAndChats();
  }, [refreshAuthAndChats]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    document.documentElement.classList.toggle("reduced-motion", reducedMotion);
  }, [reducedMotion]);

  useEffect(() => {
    if (activeChatId) sessionStorage.setItem("crewforge.private.chat", activeChatId);
  }, [activeChatId]);

  const handleNewChat = async () => {
    const created = await api.createChat("New Chat");
    setNavigationOpen(false);
    setChats((prev) => [created, ...prev]);
    setActiveChatId(created.chat_id);
    setView("chat");
  };

  const handleDeleteChat = async (e: React.MouseEvent, chatId: string) => {
    e.stopPropagation();
    await api.deleteChat(chatId);
    await loadChats();
  };

  const handleInspectRun = (runId: string) => {
    setNavigationOpen(false);
    setInspectRunId(runId);
    setView("mission-control");
  };

  const handleAuthenticated = async () => {
    resetAccountState();
    await refreshAuthAndChats();
  };

  const handleLogout = async () => {
    try {
      await api.logout();
    } catch {
      /* ignore */
    }
    resetAccountState();
    await refreshAuthAndChats();
  };

  useEffect(() => {
    function readLocation() {
      if (window.location.hash === "#judge-connect") {
        window.history.replaceState(window.history.state, "", "/connect");
      }
      setConnectOpen(isConnectRoute());
      setGuestOpen(window.history.state?.crewforgeGuest === true);
    }
    readLocation();
    window.addEventListener("popstate", readLocation);
    window.addEventListener("hashchange", readLocation);
    return () => {
      window.removeEventListener("popstate", readLocation);
      window.removeEventListener("hashchange", readLocation);
    };
  }, []);

  function selectGuest(open: boolean) {
    window.history.replaceState({ ...window.history.state, crewforgeGuest: open }, "");
    setGuestOpen(open);
  }

  function openConnect(event: React.MouseEvent<HTMLAnchorElement>) {
    if (event.button !== 0 || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey
      || event.defaultPrevented) return;
    event.preventDefault();
    window.history.pushState({ crewforgeGuest: guestOpen, crewforgeConnectFromGuest: guestOpen }, "", "/connect");
    setConnectOpen(true);
    document.scrollingElement?.scrollTo?.(0, 0);
  }

  function backToChat() {
    if (window.history.state?.crewforgeConnectFromGuest && guestOpen) {
      window.history.back();
      return;
    }
    const returnToGuest = guestOpen || !authInfo || (authInfo.auth_required && !authInfo.authenticated);
    window.history.replaceState({ crewforgeGuest: returnToGuest }, "", "/");
    setGuestOpen(returnToGuest);
    setConnectOpen(false);
    setView("chat");
    document.scrollingElement?.scrollTo?.(0, 0);
  }

  const publicProps = {
    theme,
    onToggleTheme: () => setTheme((t) => (t === "dark" ? "light" : "dark")),
    onGuest: () => selectGuest(true),
    onConnect: openConnect,
    onHome: () => { selectGuest(false); setShowSignIn(false); },
    onPrivate: () => { selectGuest(false); setShowSignIn(true); },
  };

  function workspace() {
    if (guestOpen) return <GuestExperience {...publicProps} />;

    if (showSignIn) {
      return (
        <AuthPage
          authInfo={authInfo ?? { authenticated: false, auth_required: true, google_enabled: false }}
          theme={theme}
          onToggleTheme={publicProps.onToggleTheme}
          onAuthenticated={handleAuthenticated}
          onCancel={publicProps.onHome}
          cancelLabel={authInfo?.auth_required === false ? "Back to local workspace" : "Back to CrewForge"}
        />
      );
    }

    if (!authInfo || (authInfo.auth_required && !authInfo.authenticated)) {
      return <PublicLanding {...publicProps} />;
    }

    const accountKey = authInfo?.user_id || "local";
    const activeUser = authInfo?.user;

    return (
      <div className={`app-shell ${navigationCollapsed ? "workspace-collapsed" : ""}`}>
        <div className="workspace-mobile-bar">
          <button type="button" className="btn-ghost" aria-controls="workspace-sidebar"
            aria-expanded={navigationOpen} onClick={() => setNavigationOpen((open) => !open)}>
            <InterfaceIcon name="menu" /> Workspace
          </button>
          <Brand />
        </div>
        <aside id="workspace-sidebar" className={`sidebar ${navigationOpen ? "sidebar-open" : ""}`}
          aria-label="Primary Navigation">
          <div className="sidebar-brand">
            <Brand />
            <button type="button" className="icon-control workspace-collapse" aria-label="Collapse workspace navigation"
              aria-controls="workspace-sidebar" aria-expanded={!navigationCollapsed} onClick={() => setNavigationCollapsed(true)}>
              <InterfaceIcon name="panel" />
            </button>
          </div>

          <button type="button" className="btn-new-chat" onClick={handleNewChat}>
            <InterfaceIcon name="plus" /> New Chat
          </button>

          <nav className="side-nav">
            <button
              type="button"
              className={`nav-item ${view === "chat" ? "active" : ""}`}
              aria-current={view === "chat" ? "page" : undefined}
              onClick={() => { setView("chat"); setNavigationOpen(false); }}
            >
              <InterfaceIcon name="chat" /> Chats
            </button>
            <button
              type="button"
              className={`nav-item ${view === "mission-control" ? "active" : ""}`}
              aria-current={view === "mission-control" ? "page" : undefined}
              onClick={() => { setView("mission-control"); setNavigationOpen(false); }}
            >
              <InterfaceIcon name="activity" /> Mission Control
            </button>
            <button
              type="button"
              className={`nav-item ${view === "characters" ? "active" : ""}`}
              aria-current={view === "characters" ? "page" : undefined}
              onClick={() => { setView("characters"); setNavigationOpen(false); }}
            >
              <InterfaceIcon name="gallery" /> Character Set (16)
            </button>
            <button
              type="button"
              className={`nav-item ${view === "mcp" ? "active" : ""}`}
              aria-current={view === "mcp" ? "page" : undefined}
              onClick={() => { setView("mcp"); setNavigationOpen(false); }}
            >
              <InterfaceIcon name="link" /> MCP Connection
            </button>
            <button
              type="button"
              className={`nav-item ${view === "settings" ? "active" : ""}`}
              aria-current={view === "settings" ? "page" : undefined}
              onClick={() => { setView("settings"); setNavigationOpen(false); }}
            >
              <InterfaceIcon name="settings" /> Settings
            </button>
          </nav>

          <div className="recent-section">
            <div className="recent-label">Recent Chats</div>
            <div className="recent-list">
              {chats.map((c) => (
                <div
                  key={c.chat_id}
                  className={`recent-item ${view === "chat" && activeChatId === c.chat_id ? "active" : ""}`}
                >
                  <button type="button" className="recent-title"
                    aria-current={view === "chat" && activeChatId === c.chat_id ? "page" : undefined}
                    onClick={() => {
                      setActiveChatId(c.chat_id);
                      setView("chat");
                      setNavigationOpen(false);
                    }}>{c.title}</button>
                  <button
                    type="button"
                    className="recent-del"
                    title="Delete chat"
                    onClick={(e) => handleDeleteChat(e, c.chat_id)}
                  >
                    ×
                  </button>
                </div>
              ))}
            </div>
          </div>

          <div className="sidebar-footer">
            {authInfo?.authenticated && activeUser ? (
              <div className="profile-box">
                <button
                  type="button"
                  className="profile-trigger"
                  onClick={() => setProfileOpen((o) => !o)}
                >
                  <span className="profile-avatar">
                    {(activeUser.display_name || activeUser.email || "U")[0].toUpperCase()}
                  </span>
                  <span className="profile-meta">
                    <span className="profile-name">
                      {activeUser.display_name || activeUser.email || activeUser.user_id}
                    </span>
                    <span className="profile-sub">{activeUser.email || activeUser.user_id}</span>
                  </span>
                </button>
                {profileOpen && (
                  <div className="profile-menu">
                    <div className="profile-detail">
                      <strong>Account ID</strong>
                      <code>{activeUser.user_id}</code>
                    </div>
                    <div className="profile-detail">
                      <strong>Status</strong>
                      <span>
                        {activeUser.email_verified ? "Verified" : "Provisioned"}
                        {activeUser.google_linked ? " · Google" : ""}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="btn-ghost btn-sm"
                      style={{ width: "100%", marginTop: 6 }}
                      onClick={() => void handleLogout()}
                    >
                      Log out
                    </button>
                  </div>
                )}
              </div>
            ) : (
              authInfo && (
                <button
                  type="button"
                  className="btn-ghost btn-sm"
                  style={{ width: "100%", marginBottom: 6 }}
                  onClick={() => setShowSignIn(true)}
                >
                  Sign in with Google / Email
                </button>
              )
            )}
            <button
              type="button"
              className="btn-ghost btn-sm"
              style={{ width: "100%" }}
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            >
              {theme === "dark" ? "☀️ Light Mode" : "🌙 Dark Mode"}
            </button>
          </div>
        </aside>

        <main className="main-content" key={accountKey}>
          {navigationCollapsed && <div className="workspace-restore">
            <button type="button" className="icon-control" aria-label="Expand workspace navigation"
              aria-controls="workspace-sidebar" aria-expanded={false} onClick={() => setNavigationCollapsed(false)}>
              <InterfaceIcon name="panel" />
            </button>
          </div>}
          {view === "chat" && (
            <ChatView
              chatId={activeChatId}
              onChatUpdated={loadChats}
              onInspectRun={handleInspectRun}
            />
          )}
          {view === "mission-control" && <MissionControlView initialRunId={inspectRunId} />}
          {view === "characters" && <CharacterGallery />}
          {view === "mcp" && <McpView />}
          {view === "settings" && (
            <SettingsView
              theme={theme}
              onThemeChange={setTheme}
              reducedMotion={reducedMotion}
              onReducedMotionChange={setReducedMotion}
            />
          )}
        </main>
      </div>
    );
  }

  return <>
    <div hidden={connectOpen} style={{ display: connectOpen ? undefined : "contents" }}>
      {workspace()}
    </div>
    {connectOpen && <ConnectPage onBack={backToChat} theme={theme} onToggleTheme={publicProps.onToggleTheme} />}
  </>;

};

export default App;
