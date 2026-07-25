import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { getProtocol, type ProtocolExchange } from "../api";
import CopyButton from "./CopyButton";

// Raw protocol view: what actually goes over the wire to the LLM.
//
// Three layers per turn, which is the whole point of the view:
//   1. Request         -- the JSON body POSTed to /api/chat
//   2. Rendered prompt -- those messages flattened into one token sequence
//   3. Response chunks -- the NDJSON stream coming back
//
// Layer 2 is where the "chat" abstraction visibly disappears: every turn re-sends the
// entire conversation, because the model itself is stateless between requests.

function Section({
  title,
  hint,
  body,
  mono = true,
}: {
  title: string;
  hint?: string;
  body: string;
  mono?: boolean;
}) {
  return (
    <div className="mt-3">
      <div className="flex items-baseline gap-2">
        <h4 className="text-xs font-semibold uppercase tracking-wide text-neutral-500 dark:text-neutral-400">
          {title}
        </h4>
        {hint && (
          <span className="text-xs text-neutral-400 dark:text-neutral-500">
            {hint}
          </span>
        )}
        <div className="ml-auto">
          <CopyButton content={body} />
        </div>
      </div>
      <pre
        className={`mt-1 max-h-80 overflow-auto rounded-md bg-neutral-100 p-3 text-xs dark:bg-neutral-900 ${
          mono ? "font-mono" : ""
        } whitespace-pre-wrap break-words text-neutral-800 dark:text-neutral-200`}
      >
        {body}
      </pre>
    </div>
  );
}

function ExchangeView({ exchange }: { exchange: ProtocolExchange }) {
  const [open, setOpen] = useState(true);

  const request = JSON.stringify(exchange.request, null, 2);
  const chunks = exchange.chunks.map((c) => JSON.stringify(c)).join("\n");

  // The final chunk carries the timing/token counts.
  const last = exchange.chunks[exchange.chunks.length - 1] as
    | Record<string, unknown>
    | undefined;
  const evalCount = last?.["eval_count"] as number | undefined;
  const evalDuration = last?.["eval_duration"] as number | undefined;
  const tps =
    evalCount && evalDuration
      ? (evalCount / (evalDuration / 1e9)).toFixed(1)
      : undefined;

  return (
    <div className="mb-4 rounded-lg border border-neutral-200 p-3 dark:border-neutral-800">
      <button
        onClick={() => setOpen(!open)}
        className="flex w-full items-baseline gap-2 text-left"
      >
        <span className="text-xs text-neutral-400">{open ? "▾" : "▸"}</span>
        <span className="font-mono text-sm text-neutral-800 dark:text-neutral-200">
          {exchange.model}
        </span>
        <span className="text-xs text-neutral-500 dark:text-neutral-400">
          {new Date(exchange.at).toLocaleTimeString()}
        </span>
        <span className="ml-auto text-xs text-neutral-500 dark:text-neutral-400">
          {exchange.chunks.length} chunks
          {tps ? ` · ${tps} tok/s` : ""}
          {exchange.done_at ? "" : " · streaming…"}
        </span>
      </button>

      {open && (
        <>
          <Section
            title="Request"
            hint="POST /api/chat"
            body={request}
            mono={false}
          />
          {exchange.rendered_prompt !== undefined && (
            <Section
              title="Rendered prompt"
              hint="what the model actually sees"
              body={exchange.rendered_prompt}
            />
          )}
          {exchange.prompt_err && (
            <p className="mt-2 text-xs text-red-600 dark:text-red-400">
              Could not render prompt: {exchange.prompt_err}
            </p>
          )}
          <Section
            title="Response"
            hint={
              exchange.truncated > 0
                ? `NDJSON stream · ${exchange.truncated} later chunks dropped (cap reached)`
                : "NDJSON stream, one JSON object per line"
            }
            body={chunks || "(no chunks yet)"}
          />
        </>
      )}
    </div>
  );
}

export default function RawProtocol({
  chatId,
  active,
}: {
  chatId: string;
  active: boolean;
}) {
  // Only poll while this tab is on screen.
  const { data, isLoading } = useQuery({
    queryKey: ["protocol", chatId],
    queryFn: () => getProtocol(chatId),
    refetchInterval: active ? 500 : false,
    enabled: active,
  });

  const exchanges = [...(data ?? [])].reverse(); // newest first

  return (
    <div className="h-full overflow-y-auto px-4 py-4 select-text">
      <p className="mb-4 text-xs text-neutral-500 dark:text-neutral-400">
        The exact HTTP traffic between this app and the ollama server. Each turn
        re-sends the whole conversation — the model keeps no state between
        requests.
      </p>

      {isLoading && (
        <p className="text-sm text-neutral-500">Loading protocol log…</p>
      )}

      {!isLoading && exchanges.length === 0 && (
        <p className="text-sm text-neutral-500">
          No exchanges captured yet. Send a message in the Chat tab.
        </p>
      )}

      {exchanges.map((e) => (
        <ExchangeView key={e.id} exchange={e} />
      ))}
    </div>
  );
}
