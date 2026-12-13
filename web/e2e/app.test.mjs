// The built site in a real browser, with the production security headers.
// Usage:  npm run build && npm run e2e      (needs Edge or Chrome installed)
//
// Signed samples: contentauth/c2pa-rs, sdk/tests/fixtures (MIT / Apache-2.0).

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { after, before, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { serve } from './serve.mjs';

const path = (name) => fileURLToPath(new URL(name, import.meta.url));
const GENERATED_FACE = path('../test/fixtures/parity/scene.png');
const WAIT = { timeout: 180_000 };
let server, browser, context, page;
const problems = [];

before(async () => {
  server = await serve();
  const args = ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'];
  browser = await chromium.launch({ channel: process.env.BROWSER ?? 'msedge', args });
  context = await browser.newContext({ viewport: { width: 1440, height: 900 }, permissions: ['camera'] });
  page = await context.newPage();
  page.on('pageerror', (e) => problems.push(e.message));
  page.on('console', (m) => m.type() === 'error' && problems.push(m.text()));
});
after(async () => {
  await browser?.close();
  server?.close();
});

const plain = async (selector) => (await page.innerText(selector)).replace(/⁠/g, '').trim();
async function examine(file) {
  await page.goto('about:blank');
  await page.goto(server.url);
  await page.setInputFiles('input[type=file]', file);
  await page.waitForSelector('#verdict-title', WAIT);
  return plain('#verdict-title');
}

test('a picture gets a verdict, a fingerprint and a complete case file', async () => {
  await examine(GENERATED_FACE);
  assert.match(await page.innerText('.hash'), /^[0-9a-f]{64}$/);
  const [file] = await Promise.all([page.waitForEvent('download'), page.click('text=Save case file')]);
  const record = JSON.parse(readFileSync(await file.path()));
  assert.equal(record.schema, 'underlight-case/1');
  assert.deepEqual(record.evidence.map((e) => e.id), ['credentials', 'metadata', 'watermark', 'synthid', 'picture', 'face']);
  assert.equal(record.frames[0].faces.length, 2); // the mirrored edge of the picture holds a second one
});

test('the answer from the SynthID site enters the verdict', async () => {
  await page.click('text=SynthID watermark');
  await page.click('text=Watermark found');
  assert.equal(await plain('#verdict-title'), 'AI-generated');
});

test('an untrusted signature is a claim, a broken one is called out', async () => {
  assert.equal(await examine(path('fixtures/C.jpg')), 'Likely AI-generated');
  assert.equal(await examine(path('fixtures/E-sig-CA.jpg')), 'Changed after signing');
});

test('batch sorts files and reports the ones it cannot read', async () => {
  await page.click('text=Sort many files');
  await page.setInputFiles('input[type=file]', [GENERATED_FACE, path('fixtures/C.jpg'), path('app.test.mjs')]);
  await page.waitForFunction(() => document.querySelectorAll('.results tbody tr').length === 3, null, WAIT);
  assert.match(await page.innerText('.results tbody tr:last-child'), /Could not check/);
});

test('the live check starts and stops', async () => {
  await page.click('text=Check a live call');
  await page.click('text=Try it on my camera');
  await page.waitForSelector('text=Stop watching', WAIT);
  await page.waitForSelector('text=Looking for a face', WAIT);
  await page.click('text=Stop watching');
  await page.waitForSelector('text=Share the call window');
});

test('no page scrolls sideways on a phone', async () => {
  await page.setViewportSize({ width: 360, height: 760 });
  for (const name of ['examine', 'live', 'batch', 'accuracy']) {
    await page.goto(`${server.url}#${name}`);
    await page.waitForTimeout(400);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), name);
  }
});

test('nothing failed along the way, and the browser refuses to upload', async () => {
  assert.deepEqual(problems, []);
  assert.equal(await page.evaluate(() => fetch('https://example.com/', { method: 'POST', body: 'x' }).then(() => 'sent', () => 'refused')), 'refused');
});
