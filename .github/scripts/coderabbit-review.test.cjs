'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {verify} = require('./coderabbit-review.cjs');

// Sanitized fields from a completed review on go-mink#351.
const base = '8790372331138478389017c5e319b060dd3ddd16';
const head = 'c49e66ef6dac53a476cc62752e8d033dba4cfb59';
const other = 'a'.repeat(40);
const pr = {number: 351, base: {sha: base}, head: {sha: head}};
const run = {
  id: 2, app: {id: 347564}, name: 'CodeRabbit', head_sha: head,
  status: 'completed', conclusion: 'success',
};
const review = {
  user: {id: 136622811, type: 'Bot'}, commit_id: head, state: 'COMMENTED',
  body: 'Reviewing files that changed from the base of the PR and between ' +
    '8790372331138478389017c5e319b060dd3ddd16 and c49e66ef6dac53a476cc62752e8d033dba4cfb59.',
};

function check({runs = [run], reviews = [review], mergeBase = base} = {}) {
  function api(path, ...flags) {
    if (path.startsWith('/commits/' + head + '/check-runs?')) {
      return JSON.stringify({check_runs: typeof runs === 'function' ? runs() : runs});
    }
    if (path === '/pulls/351/reviews?per_page=100') {
      assert.deepEqual(flags, ['--paginate', '--slurp']);
      return JSON.stringify([[], reviews]);
    }
    assert.equal(path, '/compare/' + base + '...' + head);
    assert.deepEqual(flags, ['--jq', '.merge_base_commit.sha']);
    return mergeBase;
  }
  return verify(pr, api, async () => {});
}

test('accepts a full review on a later page', () => check());
for (const state of ['APPROVED', 'CHANGES_REQUESTED']) {
  test('counts a completed ' + state + ' review independently of approval policy', () =>
    check({reviews: [{...review, state}]}));
}
test('waits for a delayed check and then for review completion', async () => {
  const polls = [[], [{...run, status: 'in_progress', conclusion: null}], [run]];
  await check({runs: () => polls.shift()});
  assert.equal(polls.length, 0);
});
test('accepts a successful retry after a quota reset', () =>
  check({runs: [{...run, id: 1, conclusion: 'neutral'}, run]}));
test('requires a submitted review even if the check succeeded', () =>
  assert.rejects(check({reviews: []}), /No full review range/));
test('accepts the PR merge base if the base branch advanced', () =>
  check({mergeBase: other, reviews: [{...review, body: review.body.replace(base, other)}]}));

for (const conclusion of ['neutral', 'skipped', 'failure', 'cancelled']) {
  test('rejects ' + conclusion + ' even after earlier success', () =>
    assert.rejects(check({runs: [run, {...run, id: 3, conclusion}]}), /result was/));
}

for (const [name, runs] of [
  ['absent', []],
  ['another app', [{...run, app: {id: 1}}]],
  ['another commit', [{...run, head_sha: other}]],
  ['security only', [{...run, name: 'CodeRabbit Security'}]],
]) {
  test('missing review check - ' + name, () =>
    assert.rejects(check({runs}), /No CodeRabbit check/));
}
test('stops waiting for an unfinished review', () =>
  assert.rejects(check({runs: [{...run, status: 'in_progress'}]}), /Timed out/));

for (const [name, changes] of [
  ['missing range', {body: ''}],
  ['unknown format', {body: review.body.replace('Reviewing files', 'Reviewed files')}],
  ['incremental', {body: review.body.replace(base, other)}],
  ['wrong end', {body: review.body.replace(head, other)}],
  ['stale commit', {commit_id: other}],
  ['dismissed', {state: 'DISMISSED'}],
  ['another bot', {user: {id: 1, type: 'Bot'}}],
]) {
  test('rejects review - ' + name, () =>
    assert.rejects(check({reviews: [{...review, ...changes}]}), /No full review range/));
}
