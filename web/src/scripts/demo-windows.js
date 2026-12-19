// The counter endpoint retains the first 1000 windows. Keep score-relative
// indices even while the producer rolls its smaller history ahead of playback.
export const WINDOW_LIMIT = 1000;

export function collectTimings(rows, windows) {
  const first = windows.first ?? 0;
  for (let i = 0; i < windows.hopMeanMs.length && first + i < WINDOW_LIMIT; i++) {
    const row = rows[first + i] ??= {};
    row.mean = windows.hopMeanMs[i];
    row.max = windows.hopMaxMs[i];
  }
}
