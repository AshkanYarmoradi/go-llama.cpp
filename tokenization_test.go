package llama

import (
	"math"
	"testing"
)

func TestGrowNegStopsOnSizeOverflow(t *testing.T) {
	got := growNeg(func(buf []byte) int {
		if len(buf) != 8 {
			t.Fatalf("retried with buffer of %d bytes after size overflow", len(buf))
		}
		return math.MinInt32
	}, 8)
	if got != "" {
		t.Fatalf("got %q after size overflow", got)
	}
}
