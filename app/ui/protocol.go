//go:build windows || darwin

package ui

import (
	"context"
	"encoding/json"
	"net/http"
	"strconv"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
)

// Protocol capture for the desktop app's "Raw protocol" chat tab.
//
// The React UI talks to this Go server (/api/v1/chat/{id}), not to ollama -- and the
// chat handler re-encodes every ollama response into its own event shape before the
// browser sees it. So the actual LLM wire protocol is only observable here. This file
// records it into a bounded in-memory ring and exposes it at GET /api/v1/protocol.
//
// Deliberately a side channel: nothing here touches the chat streaming path, the chat
// event union, or the generated TS types, so a bug in the debug view cannot break chat.
// In-memory only -- never persisted, gone on quit.

const (
	maxExchanges     = 20  // chat turns retained, oldest evicted
	maxChunksPerExch = 500 // response chunks per turn before truncating
)

// Exchange is one chat turn as seen on the wire between this app and the ollama server.
type Exchange struct {
	ID             string            `json:"id"`
	ChatID         string            `json:"chat_id"`
	Model          string            `json:"model"`
	At             time.Time         `json:"at"`
	Request        json.RawMessage   `json:"request"`                   // POST /api/chat body
	RenderedPrompt string            `json:"rendered_prompt,omitempty"` // what the model actually sees
	PromptErr      string            `json:"prompt_err,omitempty"`
	Chunks         []json.RawMessage `json:"chunks"`            // streamed api.ChatResponse values
	Truncated      int               `json:"truncated"`         // chunks dropped past the cap
	DoneAt         *time.Time        `json:"done_at,omitempty"` // nil while streaming
}

type protocolLog struct {
	mu        sync.Mutex
	exchanges []*Exchange
	seq       int
}

func (p *protocolLog) begin(chatID, model string, req any) *Exchange {
	body, err := json.Marshal(req)
	if err != nil {
		body = json.RawMessage(`{"error":"request not marshalable"}`)
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	p.seq++
	e := &Exchange{
		ID:      time.Now().UTC().Format("150405.000") + "-" + strconv.Itoa(p.seq),
		ChatID:  chatID,
		Model:   model,
		At:      time.Now().UTC(),
		Request: body,
		Chunks:  []json.RawMessage{},
	}
	p.exchanges = append(p.exchanges, e)
	if len(p.exchanges) > maxExchanges {
		p.exchanges = p.exchanges[len(p.exchanges)-maxExchanges:]
	}
	return e
}

func (p *protocolLog) setPrompt(e *Exchange, prompt string, err error) {
	if e == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	e.RenderedPrompt = prompt
	if err != nil {
		e.PromptErr = err.Error()
	}
}

func (p *protocolLog) addChunk(e *Exchange, res any) {
	if e == nil {
		return
	}
	body, err := json.Marshal(res)
	if err != nil {
		return
	}

	p.mu.Lock()
	defer p.mu.Unlock()
	if len(e.Chunks) >= maxChunksPerExch {
		e.Truncated++
		return
	}
	e.Chunks = append(e.Chunks, body)
}

func (p *protocolLog) end(e *Exchange) {
	if e == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	now := time.Now().UTC()
	e.DoneAt = &now
}

// snapshot returns a deep-enough copy for JSON encoding without holding the lock during IO.
func (p *protocolLog) snapshot(chatID string) []Exchange {
	p.mu.Lock()
	defer p.mu.Unlock()

	out := make([]Exchange, 0, len(p.exchanges))
	for _, e := range p.exchanges {
		if chatID != "" && e.ChatID != chatID {
			continue
		}
		cp := *e
		cp.Chunks = append([]json.RawMessage(nil), e.Chunks...)
		out = append(out, cp)
	}
	return out
}

// protocol is the package-level capture buffer.
var protocol = &protocolLog{}

// capturePrompt asks the server to render the chat template without running the model,
// so the debug tab can show the literal token sequence the model sees. ollama supports
// this natively via _debug_render_only (server/routes.go, api/types.go DebugRenderOnly),
// which returns before any generation happens -- so this costs a template render, not a
// generation.
//
// Strictly best-effort: any failure is recorded on the exchange and otherwise ignored.
// The real chat request must never be delayed or broken by this.
func (s *Server) capturePrompt(ctx context.Context, c *api.Client, req *api.ChatRequest, e *Exchange) {
	if e == nil || req == nil {
		return
	}

	// Shallow copy: we only flip flags, the message slice is read-only here.
	probe := *req
	probe.DebugRenderOnly = true
	stream := false
	probe.Stream = &stream

	// Detach from the request context: this runs after the turn finishes, so if the user
	// aborted the generation the parent ctx is already cancelled -- but the template can
	// still be rendered. Generous timeout in case the model was evicted and must reload.
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 60*time.Second)
	defer cancel()

	var rendered string
	err := c.Chat(ctx, &probe, func(res api.ChatResponse) error {
		if res.DebugInfo != nil {
			rendered = res.DebugInfo.RenderedTemplate
		}
		return nil
	})
	protocol.setPrompt(e, rendered, err)
}

// getProtocol serves the captured exchanges, newest last. Optional ?chatId= filter.
func (s *Server) getProtocol(w http.ResponseWriter, r *http.Request) error {
	w.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w).Encode(map[string]any{
		"exchanges": protocol.snapshot(r.URL.Query().Get("chatId")),
	})
}
