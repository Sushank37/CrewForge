import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./theme.css";
import "./styles.css";

const RecordedGrant = React.lazy(() => import("./recordings/RecordedGrant"));

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    {window.location.pathname.replace(/\/$/, "") === "/recordings/grant-2" ? (
      <React.Suspense fallback={<p>Loading recorded comparison…</p>}>
        <RecordedGrant />
      </React.Suspense>
    ) : <App />}
  </React.StrictMode>
);
