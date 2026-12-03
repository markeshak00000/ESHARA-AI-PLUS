/* ESHARA sequence classifier — dependency-free, transparent KNN baseline.
 * Inputs are 12-frame sequences; each frame has 132 hand-landmark features.
 * This is a small supervised ML baseline, not a full sign-language translation model.
 */
export const FRAME_COUNT = 12;
export const FEATURE_SIZE = 132;
export const K_NEIGHBORS = 3;
export const MAX_DISTANCE = 0.48;

export function sequenceDistance(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== FRAME_COUNT || b.length !== FRAME_COUNT) return Infinity;
  let total = 0;
  for (let frame = 0; frame < FRAME_COUNT; frame++) {
    const left = a[frame];
    const right = b[frame];
    if (!Array.isArray(left) || !Array.isArray(right) || left.length !== FEATURE_SIZE || right.length !== FEATURE_SIZE) return Infinity;
    let squared = 0;
    for (let index = 0; index < FEATURE_SIZE; index++) {
      const delta = left[index] - right[index];
      squared += delta * delta;
    }
    total += Math.sqrt(squared / FEATURE_SIZE);
  }
  return total / FRAME_COUNT;
}

export function knnPredict(sequence, samples, applyThreshold = true) {
  if (!Array.isArray(samples) || samples.length === 0) return null;
  const nearest = samples
    .map(sample => ({ label: sample.label, distance: sequenceDistance(sequence, sample.frames) }))
    .filter(item => Number.isFinite(item.distance))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, K_NEIGHBORS);

  if (nearest.length === 0 || (applyThreshold && nearest[0].distance > MAX_DISTANCE)) return null;

  const votes = new Map();
  for (const item of nearest) {
    votes.set(item.label, (votes.get(item.label) || 0) + 1 / Math.max(item.distance, 0.025));
  }
  const ranked = [...votes.entries()].sort((a, b) => b[1] - a[1]);
  const bestLabel = ranked[0][0];
  const winning = nearest.filter(item => item.label === bestLabel);
  const averageDistance = winning.reduce((sum, item) => sum + item.distance, 0) / winning.length;
  const voteTotal = ranked.reduce((sum, item) => sum + item[1], 0);
  const voteShare = ranked[0][1] / voteTotal;

  if (applyThreshold && voteShare < 0.48) return null;
  const similarity = Math.max(0, Math.min(99, Math.round((1 - averageDistance / MAX_DISTANCE) * 100)));
  return { label: bestLabel, similarity, distance: averageDistance, voteShare };
}

export function evaluateKnn(labels, samples, options = {}) {
  const random = typeof options.random === 'function' ? options.random : Math.random;
  const holdoutRate = Number.isFinite(options.holdoutRate) ? Math.min(0.5, Math.max(0.1, options.holdoutRate)) : 0.2;
  const minSamples = Number.isInteger(options.minSamples) ? Math.max(3, options.minSamples) : 3;
  const train = [];
  const test = [];

  for (const label of labels) {
    const items = samples.filter(sample => sample.label === label);
    if (items.length < minSamples) continue;
    const shuffled = [...items];
    for (let index = shuffled.length - 1; index > 0; index--) {
      const swapIndex = Math.floor(random() * (index + 1));
      [shuffled[index], shuffled[swapIndex]] = [shuffled[swapIndex], shuffled[index]];
    }
    const testCount = Math.max(1, Math.floor(items.length * holdoutRate));
    test.push(...shuffled.slice(0, testCount));
    train.push(...shuffled.slice(testCount));
  }

  if (test.length === 0 || train.length < 2) return null;
  let correct = 0;
  for (const item of test) {
    const prediction = knnPredict(item.frames, train, false);
    if (prediction?.label === item.label) correct++;
  }
  return {
    accuracy: Math.round((correct / test.length) * 100),
    correct,
    tested: test.length,
    classes: new Set(test.map(item => item.label)).size
  };
}
