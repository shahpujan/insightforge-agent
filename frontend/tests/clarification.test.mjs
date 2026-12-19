import test from 'node:test';
import assert from 'node:assert/strict';
import { researchService, runPreferences } from '../src/lib/services.ts';

test('a revision posts a new brief with the same sources and no second upload', async () => {
    const storage = new Map();
    globalThis.sessionStorage = { setItem: storage.set.bind(storage), getItem: storage.get.bind(storage) };
    const calls = [];
    globalThis.fetch = async (url, options) => {
        calls.push([new URL(url).pathname, options.method, JSON.parse(options.body)]);
        return Response.json({ run_id: 'run-' + calls.length }, { status: 202 });
    };
    const scope = {
        selected_sources: ['uploaded_pdf', 'prior_report', 'web_search', 'database'],
        document_ids: ['pdf1', 'pdf2'], prior_report_ids: ['prior1'],
    };
    const first = await researchService.start('Compare risks', scope);
    assert.equal(runPreferences('unrelated'), undefined);
    const next = await researchService.start('Compare AI strategy risks in 2025', runPreferences(first.run_id));
    assert.notEqual(first.run_id, next.run_id);
    assert.deepEqual(runPreferences(first.run_id), scope);
    assert.deepEqual(runPreferences(next.run_id), scope);
    assert.deepEqual(calls, [
        ['/research/run', 'POST', { ...scope, research_brief: 'Compare risks' }],
        ['/research/run', 'POST', { ...scope, research_brief: 'Compare AI strategy risks in 2025' }],
    ]);
});

for (const status of ['CLARIFICATION_REQUIRED', 'COMPLETE']) {
    test('stream delivers and closes on ' + status, () => {
        const stream = { closed: false, close() { this.closed = true; } };
        globalThis.EventSource = function () { return stream; };
        const updates = [];
        const unsubscribe = researchService.subscribe('run', data => updates.push(data), assert.fail);
        stream.onmessage({ data: JSON.stringify({ status: 'PLANNING' }) });
        assert.equal(stream.closed, false);
        const final = { status, research_brief: 'Compare risks',
            clarification_question: status === 'COMPLETE' ? null : 'Which risks?' };
        stream.onmessage({ data: JSON.stringify(final) });
        assert.equal(stream.closed, true);
        assert.deepEqual(updates.at(-1), final);
        unsubscribe();
    });
}
