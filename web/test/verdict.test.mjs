import assert from 'node:assert/strict';
import test from 'node:test';
import { band, decide, probability } from '../src/lib/verdict.js';

const model = (id, p, direction = 'generated') => ({ id, p, direction, basis: 'statistical', status: p >= 0.65 ? 'found' : 'clean', finding: `${id} says ${p}` });
const signed = (direction) => ({ id: 'credentials', direction, basis: 'signed', status: 'found', finding: 'signed' });
const clean = { id: 'watermark', status: 'clean', finding: 'none' };

test('bands meet without gaps', () => {
  assert.deepEqual([0, 0.35, 0.36, 0.64, 0.65, 0.89, 0.9, 1].map(band),
    ['unlikely', 'unlikely', 'unclear', 'unclear', 'leaning', 'leaning', 'likely', 'likely']);
});

test('probabilities average the logits, then calibrate', () => {
  assert.equal(probability([0, 0], { scale: 2, offset: 0 }), 0.5);
  assert.ok(Math.abs(probability([1, 3], { scale: 0.5, offset: -1 }) - 0.5) < 1e-12);
});

test('a signature that says AI beats models that see nothing', () => {
  const v = decide([model('picture', 0.01), signed('generated')]);
  assert.equal(v.level, 'proven');
  assert.deepEqual(v.decidedBy, ['credentials']);
});

test('a signature outranks an embedded mark, which outranks a claim', () => {
  const e = (id, basis) => ({ id, basis, direction: 'generated', status: 'found', finding: id });
  assert.deepEqual(decide([e('c', 'claimed'), e('b', 'embedded'), e('a', 'signed')]).decidedBy, ['a']);
  assert.deepEqual(decide([e('c', 'claimed'), e('b', 'embedded')]).decidedBy, ['b']);
});

test('an unsigned claim is likely, not proven', () => {
  assert.equal(decide([{ id: 'm', basis: 'claimed', direction: 'generated', status: 'found', finding: 'm' }]).level, 'likely');
});

test('one alarmed model is enough: a swapped face sits in a genuine video', () => {
  const v = decide([model('picture', 0.02), model('motion', 0.05), model('face', 0.97, 'manipulated')]);
  assert.equal(v.level, 'likely');
  assert.equal(v.kind, 'manipulated');
});

test('a contradiction with a camera signature is pointed out', () => {
  const v = decide([signed('camera'), model('picture', 0.95)]);
  assert.equal(v.level, 'likely');
  assert.match(v.reason, /contradicts the camera signature/);
});

test('a broken signature is never a clean result, and an alarmed model still wins', () => {
  const broken = { id: 'credentials', direction: 'broken', basis: 'signed', status: 'found', finding: 'changed.' };
  assert.equal(decide([broken, model('picture', 0.01)]).headline, 'Changed after signing');
  assert.equal(decide([broken, model('picture', 0.01)]).level, 'unclear');
  assert.equal(decide([broken]).level, 'unclear');
  assert.equal(decide([broken, model('picture', 0.97)]).level, 'likely');
});

test('nothing found never reads as proof', () => {
  const v = decide([clean, model('picture', 0.05)]);
  assert.equal(v.level, 'clear');
  assert.match(v.reason, /not proof/);
  assert.doesNotMatch(v.headline, /real|authentic|genuine/i);
});

test('only a camera signature with calm models counts as captured', () => {
  assert.equal(decide([signed('camera'), model('picture', 0.05)]).level, 'captured');
  assert.equal(decide([signed('camera')]).level, 'captured');
});

test('without any reading the answer is that there is none', () => {
  assert.equal(decide([clean]).level, 'unclear');
  assert.equal(decide([]).level, 'unclear');
});

test('a voice names itself in the headline, and loses to a more alarmed face', () => {
  const voice = { ...model('voice', 0.93), headlines: { proven: 'AI-generated voice', likely: 'Likely an AI voice', leaning: 'Possibly an AI voice' } };
  assert.equal(decide([model('picture', 0.1), voice]).headline, 'Likely an AI voice');
  assert.equal(decide([{ ...voice, p: 0.7 }]).headline, 'Possibly an AI voice');
  assert.equal(decide([voice, model('face', 0.98, 'manipulated')]).headline, 'Likely a manipulated face');
});
