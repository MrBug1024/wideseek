// Run with node --test tests/web_agent_render.test.cjs. No browser, credentials or network.
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');
const app = vm.createContext({window: {}, document: {addEventListener() {}}, URL});
vm.runInContext(readFileSync(join(__dirname, '../web/app.js'), 'utf8'), app);
const image = 'https://pictures.example/a.jpeg?size=full&v=2';
const rows = Array.from({length: 5}, (_, i) => ({title: `Page ${i + 1}`, url: `https://pages.example/${i + 1}`}));

test('an old answer renders its original picture, page and citation number', () => {
  const answer = '| Plate | Source |\n|---|---|\n| `' + image + '` | [5] |\n\nCode: `[2]`';
  const old = {answer, sources: rows};
  const {md, sources, count} = app.renderAgentAnswer(old, 't2');
  assert.match(md, /<img src="https:\/\/pictures\.example\/a\.jpeg\?size=full&amp;v=2"/);
  assert.match(md, /href="https:\/\/pictures\.example\/a\.jpeg\?size=full&amp;v=2" target="_blank"/);
  assert.match(md, /t2-src-5/);
  assert.equal(count, 1);
  assert.match(sources, /Cited sources \(1\)/);
  assert.match(sources, /id="t2-src-5"/);
  assert.match(sources, /Other pages consulted \(4\)/);
  assert.deepEqual(old, {answer, sources: rows});
  assert.ok(rows.every(row => row.source_id === undefined));
});

test('linked pictures, explicit images and URLs supplied by the media response render inline', () => {
  const asset = 'https://assets.example/show?id=49';
  const result = app.renderMarkdown(`![Chart](${asset})\n\n[Original](${image})\n\n${asset}`, [], 't1', {images: [{url: asset, alt: 'Plate 3'}]});
  assert.equal((result.match(/<img /g) || []).length, 3);
  assert.match(result, /alt="Plate 3"/);
  assert.match(result, /referrerpolicy="no-referrer"/);
  assert.match(result, /Open original image ↗/);
});

test('ordinary links, code blocks and local addresses remain text or links', () => {
  const code = '```text\n' + image + '\n```';
  const result = app.renderMarkdown(`${code}\n\nhttps://papers.example/archive\n\n\`http://127.0.0.1/private.png\``, [], 't1', {});
  assert.doesNotMatch(result, /<img /);
  assert.match(result, /href="https:\/\/papers\.example\/archive"/);
  assert.match(result, /<pre><code>/);
});
