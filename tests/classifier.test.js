import test from 'node:test';
import assert from 'node:assert/strict';
import { FRAME_COUNT, FEATURE_SIZE, sequenceDistance, knnPredict, evaluateKnn } from '../js/classifier.js';

function makeSequence(value) {
  return Array.from({ length: FRAME_COUNT }, (_, frame) =>
    Array.from({ length: FEATURE_SIZE }, (_, feature) => value + frame * 0.0001 + feature * 0.000001)
  );
}
function sample(label, value) {
  return { label, frames: makeSequence(value) };
}

test('sequenceDistance returns zero for identical sequences', () => {
  const sequence = makeSequence(0.1);
  assert.equal(sequenceDistance(sequence, sequence), 0);
});

test('sequenceDistance rejects malformed feature shapes', () => {
  assert.equal(sequenceDistance([], []), Infinity);
  assert.equal(sequenceDistance([[]], [[]]), Infinity);
});

test('KNN identifies a class from its nearest labeled sequences', () => {
  const training = [sample('مرحبا', 0.1), sample('مرحبا', 0.101), sample('مرحبا', 0.102), sample('شكرا', 0.28)];
  const prediction = knnPredict(makeSequence(0.1005), training);
  assert.equal(prediction?.label, 'مرحبا');
  assert.ok(prediction.similarity > 90);
});

test('KNN can reject a movement far from every training sample', () => {
  const training = [sample('مرحبا', 0.1), sample('مرحبا', 0.101), sample('شكرا', 0.28)];
  assert.equal(knnPredict(makeSequence(1.2), training), null);
});

test('holdout evaluation keeps the test samples out of the training fold', () => {
  const labels = ['أ', 'ب'];
  const samples = [
    sample('أ', 0.10), sample('أ', 0.101), sample('أ', 0.102), sample('أ', 0.103), sample('أ', 0.104),
    sample('ب', 0.30), sample('ب', 0.301), sample('ب', 0.302), sample('ب', 0.303), sample('ب', 0.304)
  ];
  const result = evaluateKnn(labels, samples, { random: () => 0.5 });
  assert.ok(result);
  assert.equal(result.tested, 2);
  assert.equal(result.classes, 2);
  assert.equal(result.accuracy, 100);
});
