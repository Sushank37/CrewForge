"""Run-scoped peer-to-peer MessageBus with persisted delivery and consumption tracking."""

from __future__ import annotations

import hashlib
import json

from crewforge.schemas import AgentMessage, AgentSpec, ExecutionEvent, OutgoingMessageInstruction
from crewforge.storage.database import Database


class MessageBus:
    """Delivers and tracks validated peer-to-peer and broadcast messages within a run."""

    def __init__(
        self,
        database: Database,
        *,
        max_message_chars: int = 1000,
        max_messages_per_turn: int = 3,
    ) -> None:
        self._db = database
        self._max_message_chars = max_message_chars
        self._max_messages_per_turn = max_messages_per_turn

    @staticmethod
    def build_recipient_lookup(agents: list[AgentSpec]) -> tuple[dict[str, str], list[str]]:
        """Map local handles (agent_ref, agent_id, role) to trusted agent_ids."""
        lookup: dict[str, str] = {"lead": "lead"}
        all_agent_ids: list[str] = []
        for agent in agents:
            all_agent_ids.append(agent.agent_id)
            lookup[agent.agent_id] = agent.agent_id
            if agent.agent_ref:
                lookup[agent.agent_ref] = agent.agent_id
                lookup[agent.agent_ref.lower()] = agent.agent_id
            lookup[agent.role.lower()] = agent.agent_id
        return lookup, all_agent_ids

    async def send_message(
        self,
        *,
        run_id: str,
        sender_id: str,
        recipient_id: str | None,
        all_agent_ids: list[str],
        message_type: str,
        content: str,
        related_claim_ids: list[str] | None = None,
        artifact_refs: list[tuple[str, int]] | None = None,
        correlation_id: str | None = None,
    ) -> AgentMessage:
        """Persist and enqueue a direct or broadcast message inside the run."""
        bounded_content = content.strip()
        if len(bounded_content) > self._max_message_chars:
            bounded_content = bounded_content[: self._max_message_chars - 3] + "..."

        if recipient_id is None:
            delivery_targets = list(dict.fromkeys(a for a in all_agent_ids if a != sender_id))
        else:
            delivery_targets = [recipient_id]

        msg = AgentMessage(
            run_id=run_id,
            sender_id=sender_id,
            recipient_id=recipient_id,
            message_type=message_type,
            content=bounded_content,
            related_claim_ids=list(related_claim_ids or []),
            delivery_status="pending",
        )
        metadata = {"artifact_refs": artifact_refs or [], "correlation_id": correlation_id}
        if artifact_refs or correlation_id:
            identity = json.dumps([
                run_id, sender_id, recipient_id, sorted(delivery_targets), message_type,
                bounded_content,
                msg.related_claim_ids, metadata,
            ], sort_keys=True)
            msg = msg.model_copy(update={
                "message_id": "msg_" + hashlib.sha256(identity.encode()).hexdigest(),
            })
        await self._db.insert_message(msg, delivery_targets, ExecutionEvent(
            run_id=run_id, event_type="message_sent", actor=sender_id,
            message=f"Sent {message_type} message to {recipient_id or 'broadcast'}.",
            payload={"message_id": msg.message_id, "recipient_id": recipient_id,
                     "related_claim_ids": msg.related_claim_ids, **metadata},
        ))
        return msg

    async def dispatch_instructions(
        self,
        *,
        run_id: str,
        sender_id: str,
        instructions: list[OutgoingMessageInstruction],
        agents: list[AgentSpec],
        created_claim_ids: list[str],
    ) -> list[AgentMessage]:
        """Validate and send structured outgoing message instructions emitted by a specialist."""
        if not instructions:
            return []

        lookup, all_agent_ids = self.build_recipient_lookup(agents)
        sent: list[AgentMessage] = []

        for item in instructions[: self._max_messages_per_turn]:
            raw_recipient = item.recipient_ref.strip() if item.recipient_ref else ""
            if not raw_recipient or raw_recipient.lower() in {"all", "broadcast", "*"}:
                resolved_recipient: str | None = None
            else:
                resolved_recipient = lookup.get(raw_recipient) or lookup.get(raw_recipient.lower())
                if resolved_recipient is None or resolved_recipient == sender_id:
                    await self._db.append_event(
                        ExecutionEvent(
                            run_id=run_id,
                            event_type="message_rejected",
                            actor=sender_id,
                            message=(
                                f"Ignored invalid or self-addressed recipient '{raw_recipient}'."
                            ),
                        )
                    )
                    continue

            related_claims = [
                created_claim_ids[idx]
                for idx in item.related_claim_indices
                if 0 <= idx < len(created_claim_ids)
            ]
            msg = await self.send_message(
                run_id=run_id,
                sender_id=sender_id,
                recipient_id=resolved_recipient,
                all_agent_ids=all_agent_ids,
                message_type=item.message_type,
                content=item.content,
                related_claim_ids=related_claims,
            )
            sent.append(msg)

        return sent

    async def read_inbox(
        self,
        *,
        run_id: str,
        recipient_id: str,
        mark_delivered: bool = True,
    ) -> list[AgentMessage]:
        """Read pending/delivered inbox messages for an agent in the same run."""
        messages = await self._db.get_pending_messages_for_agent(
            run_id=run_id,
            recipient_id=recipient_id,
            mark_delivered=mark_delivered,
        )
        return messages

    async def mark_consumed(
        self,
        *,
        run_id: str,
        recipient_id: str,
        messages: list[AgentMessage],
    ) -> None:
        """Mark delivered messages as consumed once incorporated into model context."""
        if not messages:
            return
        msg_ids = [m.message_id for m in messages]
        await self._db.mark_messages_consumed(
            run_id=run_id,
            recipient_id=recipient_id,
            message_ids=msg_ids,
        )

    async def agents_with_pending_messages(self, run_id: str) -> list[str]:
        """List specialist agent IDs with unconsumed messages in this run."""
        return await self._db.list_agents_with_pending_messages(run_id)
