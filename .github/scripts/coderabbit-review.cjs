'use strict';

const {execFileSync} = require('node:child_process');
const {readFileSync} = require('node:fs');
const {setTimeout: sleep} = require('node:timers/promises');

// GitHub App ID for the check and bot account ID for the submitted review.
const appID = 347564;
const botID = 136622811;

function get(path, ...flags) {
  const endpoint = 'repos/' + process.env.GITHUB_REPOSITORY + path;
  return execFileSync('gh', ['api', endpoint, ...flags], {
    encoding: 'utf8', maxBuffer: 32 * 1024 * 1024,
  }).trim();
}

function latestRun(api, head) {
  const result = JSON.parse(api('/commits/' + head +
    '/check-runs?app_id=' + appID + '&check_name=CodeRabbit&filter=latest'));
  return result.check_runs
    .filter(r => r.app?.id === appID && r.name === 'CodeRabbit' && r.head_sha === head)
    .sort((a, b) => b.id - a.id)[0];
}

function hasFullReview(api, pr) {
  // The app check also succeeds on incremental reviews. Match the bot's own
  // report for this PR and commit. Missing or unfamiliar formats fail closed.
  const reviews = JSON.parse(api('/pulls/' + pr.number + '/reviews?per_page=100',
    '--paginate', '--slurp')).flat();
  const range = /^Reviewing files that changed from the base of the PR and between ([0-9a-f]{40}) and ([0-9a-f]{40})\.$/m;
  const starts = reviews
    .filter(r => r.user?.id === botID && r.user.type === 'Bot' &&
      r.commit_id === pr.head.sha && ['COMMENTED', 'APPROVED', 'CHANGES_REQUESTED'].includes(r.state))
    .map(r => r.body?.match(range))
    .filter(m => m && m[2] === pr.head.sha)
    .map(m => m[1]);
  if (starts.includes(pr.base.sha)) return true;
  // The target may have advanced since the PR branched.
  return starts.length > 0 && starts.includes(api('/compare/' + pr.base.sha +
    '...' + pr.head.sha, '--jq', '.merge_base_commit.sha'));
}

async function verify(pr, api = get, wait = sleep) {
  const head = pr.head.sha;
  for (let attempt = 0; attempt < 72; attempt++) {
    const run = latestRun(api, head);
    if (run?.status === 'completed') {
      if (run.conclusion !== 'success') throw Error('CodeRabbit result was ' + run.conclusion);
      if (!hasFullReview(api, pr)) throw Error('No full review range for this PR and commit');
      console.log('Verified CodeRabbit full review for ' + head);
      return;
    }
    if (!run && attempt >= 6) throw Error('No CodeRabbit check for ' + head);
    await wait(15000);
  }
  throw Error('Timed out waiting for CodeRabbit');
}

if (require.main === module) {
  const {pull_request: pr} = JSON.parse(readFileSync(process.env.GITHUB_EVENT_PATH));
  verify(pr).catch(error => {
    console.error('::error::' + error.message.split('\n')[0]);
    console.error('Request @coderabbitai full review when capacity is available. ' +
      'Re-run this job once the review finishes if needed.');
    process.exitCode = 1;
  });
}

module.exports = {verify};
