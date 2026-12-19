import test from 'node:test';
import assert from 'node:assert/strict';
import { researchService, shareUrl } from '../src/lib/services.ts';

const token = 'header.payload.signature';
const report = {report_id: 'sample', research_brief: 'Demand',
    markdown_report: '# Findings\n**Confidence: HIGH**\n[UNVERIFIED] [Source: example.org]'};
const signal = new AbortController().signal;

test('create a fragment link and redeem only through the Bearer header', async t => {
    const requests = t.mock.method(globalThis, 'fetch', async (url, options) => {
        assert.equal(options.cache, 'no-store');
        assert.ok(!url.includes(token));
        if (options.method === 'POST') {
            assert.ok(url.endsWith('/reports/sample/share'));
            return Response.json({token, expires_in: 604800});
        }
        assert.ok(url.endsWith('/shared/reports'));
        assert.equal(options.headers.Authorization, 'Bearer ' + token);
        assert.equal(options.redirect, 'error');
        return Response.json(report);
    });
    const result = await researchService.share('sample');
    assert.equal(result.expires_in, 604800);
    const link = new URL(shareUrl('https://example.org', result.token));
    assert.equal(link.pathname, '/shared/report');
    assert.equal(link.search, '');
    assert.deepEqual(await researchService.sharedReport(link.hash, signal), report);
    assert.equal(requests.mock.callCount(), 2);
});

test('incomplete or malformed links do not contact the backend', async t => {
    const requests = t.mock.method(globalThis, 'fetch', async () => Response.error());
    for (const fragment of ['', '#token=', '#token=bad', '#report_id=sample'])
        await assert.rejects(researchService.sharedReport(fragment, signal), /missing or invalid/);
    assert.equal(requests.mock.callCount(), 0);
});

test('invalid, expired, unavailable and server errors use safe messages', async t => {
    for (const [status, message] of [[401, /invalid or has expired/], [404, /no longer available/],
        [409, /no longer available/], [503, /try again later/], [200, /could not be read/]]) {
        t.mock.method(globalThis, 'fetch', async () => Response.json({detail: token}, {status}));
        await assert.rejects(researchService.sharedReport('#token=' + token, signal),
            err => message.test(err.message) && !err.message.includes(token));
    }
});
