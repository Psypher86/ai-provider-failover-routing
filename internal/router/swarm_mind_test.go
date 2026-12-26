package router

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/andrewbakercloudscale/claude-burst/internal/config"
)

// mindRoute answers a plain request with text after delay, and a streamed
// one with a stream of it. It keeps the bodies it was sent.
type mindRoute struct {
	*httptest.Server
	mu     sync.Mutex
	bodies []string
}

func (m *mindRoute) calls() []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]string(nil), m.bodies...)
}

func newMindRoute(t *testing.T, status int, delay time.Duration, text string) *mindRoute {
	t.Helper()
	m := &mindRoute{}
	m.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		m.mu.Lock()
		m.bodies = append(m.bodies, string(b))
		m.mu.Unlock()
		select {
		case <-r.Context().Done():
			return
		case <-time.After(delay):
		}
		if status != http.StatusOK {
			http.Error(w, `{"error":{"message":"no"}}`, status)
			return
		}
		if wantsStream(b) {
			w.Header().Set("content-type", "text/event-stream")
			_, _ = fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", text)
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
			return
		}
		w.Header().Set("content-type", "application/json")
		_, _ = fmt.Fprintf(w, `{"choices":[{"message":{"content":%q},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3}}`, text)
	}))
	t.Cleanup(m.Close)
	return m
}

// mindServer has a lane of workers and a combiner outside it, marked paid.
func mindServer(t *testing.T, hm config.HiveMindConfig, exhausted string, combiner *mindRoute, workers ...*mindRoute) (*Server, string) {
	t.Helper()
	primary, _ := swarmPrimary(t, false)
	cfg := config.Default()
	cfg.Primary = config.RouteConfig{Provider: "oauth-passthrough", BaseURL: primary.URL, FailoverStrategy: "subscription-limit"}
	var names []string
	for i, wk := range workers {
		rc := swarmRC(t, fmt.Sprintf("worker%d", i), wk.Server)
		rc.Free = true
		cfg.FallbackRoutes = append(cfg.FallbackRoutes, rc)
		names = append(names, rc.Name)
	}
	cfg.FallbackRoutes = append(cfg.FallbackRoutes, swarmRC(t, "combiner", combiner.Server))
	lane := helpersLane(names...)
	lane.Mode, lane.WhenExhausted = config.ModeMind, exhausted
	cfg.Swarm.HiveWorkers = []config.HiveLaneConfig{lane}
	hm.Combiner = "combiner"
	cfg.Swarm.HiveMind = &hm
	if err := cfg.ValidateSwarm(); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	mpath := filepath.Join(dir, "metrics.jsonl")
	s, err := New(cfg, filepath.Join(dir, "state.json"), mpath, log.New(io.Discard, "", 0))
	if err != nil {
		t.Fatal(err)
	}
	return s, mpath
}

func TestHiveMindCombinesIndependentAnswers(t *testing.T) {
	a := newMindRoute(t, 200, 0, "alpha view")
	b := newMindRoute(t, 200, 0, "beta view")
	c := newMindRoute(t, 200, 0, "the combined answer")
	s, mpath := mindServer(t, config.HiveMindConfig{}, "error", c, a, b)
	rr := scoutSend(s, context.Background(), scoutBody)
	out := rr.Body.String()
	if rr.Code != 200 || !strings.Contains(out, "the combined answer") || strings.Contains(out, "alpha view") || strings.Contains(out, "beta view") {
		t.Fatalf("status %d body %s", rr.Code, out)
	}
	if !strings.Contains(out, "content_block_delta") {
		t.Fatalf("the reply was not streamed: %s", out)
	}
	for _, wk := range []*mindRoute{a, b} {
		got := wk.calls()
		if len(got) != 1 || strings.Contains(got[0], "Draft") || strings.Contains(got[0], " view") {
			t.Fatalf("a worker saw more than the request: %q", got)
		}
	}
	got := c.calls()
	if len(got) != 1 || !strings.Contains(got[0], "alpha view") || !strings.Contains(got[0], "beta view") || !strings.Contains(got[0], `"hi"`) {
		t.Fatalf("the combiner was sent %q", got)
	}
	m, _ := os.ReadFile(mpath)
	if n := strings.Count(string(m), `"swarm":"hive_mind"`); n != 3 || !strings.Contains(string(m), "combining 2 drafts") {
		t.Fatalf("%d hive_mind rows, want 3: %s", n, m)
	}
}

func TestHiveMindGoesOnWithoutFailedAndSlowWorkers(t *testing.T) {
	good := newMindRoute(t, 200, 0, "good view")
	bad := newMindRoute(t, 500, 0, "")
	slow := newMindRoute(t, 200, 20*time.Second, "slow view")
	c := newMindRoute(t, 200, 0, "combined")
	s, _ := mindServer(t, config.HiveMindConfig{WaitSeconds: 1}, "error", c, good, bad, slow)
	start := time.Now()
	rr := scoutSend(s, context.Background(), scoutBody)
	if took := time.Since(start); took > 8*time.Second {
		t.Fatalf("waited %s for a slow worker", took)
	}
	got := c.calls()
	if !strings.Contains(rr.Body.String(), "combined") || len(got) != 1 || !strings.Contains(got[0], "good view") || strings.Contains(got[0], "Draft 2") {
		t.Fatalf("status %d body %s combiner sent %q", rr.Code, rr.Body, got)
	}
}

func TestHiveMindCombinerFailing(t *testing.T) {
	a := newMindRoute(t, 200, 0, "alpha view")
	b := newMindRoute(t, 200, 0, "beta view")
	c := newMindRoute(t, 402, 0, "")
	s, _ := mindServer(t, config.HiveMindConfig{}, "error", c, a, b)
	rr := scoutSend(s, context.Background(), scoutBody)
	got := a.calls()
	if rr.Code != 200 || len(got) != 2 || !strings.Contains(got[1], "beta view") {
		t.Fatalf("a lane route did not combine instead: %d %s; sent %q", rr.Code, rr.Body, got)
	}
}

func TestHiveMindExhaustedTakesTheNormalPath(t *testing.T) {
	a, b, c := newMindRoute(t, 402, 0, ""), newMindRoute(t, 402, 0, ""), newMindRoute(t, 402, 0, "")
	s, _ := mindServer(t, config.HiveMindConfig{}, "primary", c, a, b)
	for i := 0; i < 2; i++ { // the second time every route is resting
		if rr := swarmSend(t, s, "claude-haiku-4-5"); rr.Code != 200 || !strings.Contains(rr.Body.String(), "ok") {
			t.Fatalf("request %d: %d %s", i+1, rr.Code, rr.Body)
		}
	}
	if n := len(a.calls()); n != 1 {
		t.Fatalf("a resting worker was called %d times", n)
	}
}

func TestHiveMindSkipsBigRequests(t *testing.T) {
	a, b, c := newMindRoute(t, 200, 0, "a"), newMindRoute(t, 200, 0, "b"), newMindRoute(t, 200, 0, "c")
	s, _ := mindServer(t, config.HiveMindConfig{MaxInputTokens: 10}, "error", c, a, b)
	if rr := scoutSend(s, context.Background(), scoutBody); rr.Code != 200 {
		t.Fatalf("%d %s", rr.Code, rr.Body)
	}
	if len(a.calls()) != 1 || len(b.calls()) != 0 || len(c.calls()) != 0 {
		t.Fatal("a big request went to the Hive Mind")
	}
}

func TestHiveMindCancelledByClient(t *testing.T) {
	a, b, c := newMindRoute(t, 200, 20*time.Second, "a"), newMindRoute(t, 200, 20*time.Second, "b"), newMindRoute(t, 200, 0, "c")
	s, _ := mindServer(t, config.HiveMindConfig{}, "error", c, a, b)
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(100*time.Millisecond, cancel)
	start := time.Now()
	scoutSend(s, ctx, scoutBody)
	if time.Since(start) > 5*time.Second || len(c.calls()) != 0 {
		t.Fatal("the Hive Mind went on after Claude Code cancelled")
	}
}

func TestWithDraftsKeepsToolResults(t *testing.T) {
	body := `{"model":"m","tools":[{"name":"Read"}],"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"file"}]}]}`
	out, ok := withDrafts([]byte(body), []string{"one"})
	var v struct {
		Tools    []any
		Messages []struct{ Content []map[string]any }
	}
	if !ok || json.Unmarshal(out, &v) != nil || len(v.Tools) != 1 || len(v.Messages) != 1 {
		t.Fatalf("%v %s", ok, out)
	}
	if c := v.Messages[0].Content; len(c) != 2 || c[0]["type"] != "tool_result" || !strings.Contains(c[1]["text"].(string), "one") {
		t.Fatalf("the tool result must stay first: %s", out)
	}
	if _, ok := withDrafts([]byte(`{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"{"}]}`), nil); ok {
		t.Fatal("a request ending in an assistant message was accepted")
	}
}

func TestDraftWritesToolCallsAsProposals(t *testing.T) {
	d := &draftWriter{header: http.Header{}}
	_, _ = d.Write([]byte(`{"content":[{"type":"text","text":"look"},{"type":"tool_use","name":"Read","input":{"p":"x"}}]}`))
	if got := d.draft(); !strings.Contains(got, "look") || !strings.Contains(got, `would call the tool Read with {"p":"x"}`) {
		t.Fatal(got)
	}
}

func TestHiveMindValidation(t *testing.T) {
	route := func(name string, free bool) config.RouteConfig {
		return config.RouteConfig{Provider: "openai-compatible", BaseURL: "https://" + name, Model: "m", KeychainService: "claude-burst-" + name, Name: name, Free: free}
	}
	for _, tc := range []struct {
		name, want string // want "" accepts
		change     func(*config.Config)
	}{
		{"free workers, paid combiner", "", func(*config.Config) {}},
		{"no combiner", "combiner", func(c *config.Config) { c.Swarm.HiveMind.Combiner = "" }},
		{"no block", "combiner", func(c *config.Config) { c.Swarm.HiveMind = nil }},
		{"unknown combiner", "no active route", func(c *config.Config) { c.Swarm.HiveMind.Combiner = "x" }},
		{"primary combiner", "subscription", func(c *config.Config) { c.Swarm.HiveMind.Combiner = "primary" }},
		{"combiner with the login", "login", func(c *config.Config) {
			c.FallbackRoutes = append(c.FallbackRoutes, config.RouteConfig{Provider: "oauth-passthrough", BaseURL: "https://l", Name: "l"})
			c.Swarm.HiveMind.Combiner = "l"
		}},
		{"paid worker", "free", func(c *config.Config) { c.Swarm.HiveWorkers[0].Routes = []string{"a", "paid"} }},
		{"paid worker allowed", "", func(c *config.Config) {
			c.Swarm.HiveWorkers[0].Routes = []string{"a", "paid"}
			c.Swarm.HiveMind.AllowPaid = true
		}},
		{"one worker twice", "two different", func(c *config.Config) { c.Swarm.HiveWorkers[0].Routes = []string{"a", "a"} }},
		{"too many minds", "2 to 4", func(c *config.Config) { c.Swarm.HiveMind.Minds = 5 }},
		{"one mind", "2 to 4", func(c *config.Config) { c.Swarm.HiveMind.Minds = 1 }},
		{"overflow", "unknown mode", func(c *config.Config) { c.Swarm.OverflowMode = config.ModeMind }},
	} {
		c := config.Default()
		c.FallbackRoutes = []config.RouteConfig{route("a", true), route("b", true), route("paid", false)}
		l := helpersLane("a", "b")
		l.Mode = config.ModeMind
		c.Swarm.HiveWorkers = []config.HiveLaneConfig{l}
		c.Swarm.HiveMind = &config.HiveMindConfig{Combiner: "paid"}
		tc.change(&c)
		err := c.ValidateSwarm()
		if tc.want == "" && err != nil || tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
			t.Errorf("%s: %v", tc.name, err)
		}
	}
}
