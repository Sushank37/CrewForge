import { Brand } from "./Brand";
import { InterfaceIcon } from "./InterfaceIcon";

const suggestions = [
  { icon: "analysis", title: "Weigh a decision", prompt: "Build a decision framework for choosing between two options. Explain how to compare trade-offs and test the assumptions." },
  { icon: "layers", title: "Plan a project", prompt: "Help me turn a project idea into a plan with milestones, dependencies, and risks. Start by asking what you need to know." },
  { icon: "shield", title: "Check an argument", prompt: "Show me how to stress-test an argument by checking its premises, evidence, and strongest counterarguments." },
] as const;

export function ConversationWelcome() {
  return (
    <div className="conversation-welcome">
      <div className="welcome-emblem"><Brand variant="compact" decorative /></div>
      <h1>Intelligence, together.</h1>
      <p>One question. A coordinated team. A verified answer.</p>
    </div>
  );
}

export function PromptSuggestions({ onPick }: { onPick: (prompt: string) => void }) {
  return (
    <div className="prompt-suggestions" aria-label="Prompt suggestions">
      {suggestions.map(({ icon, title, prompt }) => (
        <button type="button" key={title} onClick={() => {
          onPick(prompt);
          document.getElementById("conversation-prompt")?.focus();
        }}>
          <InterfaceIcon name={icon} />
          <span>{title}</span>
          <InterfaceIcon name="arrow" />
        </button>
      ))}
    </div>
  );
}
