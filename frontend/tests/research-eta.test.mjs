import assert from 'node:assert/strict';
import test from 'node:test';
import { estimateResearch, remainingTime, taskEstimate } from '../src/lib/research-eta.ts';

test('remaining estimate uses planned tasks and handles elapsed time and overruns', () => {
    const plan = taskEstimate(4);
    assert.deepEqual(plan, estimateResearch('Compare cars', ['web_search'], 0, 0));
    assert.equal(remainingTime(plan, 60), 'Estimated remaining: 1–3 min');
    assert.equal(remainingTime(plan, 120), 'Estimated remaining: up to 2 min');
    assert.equal(remainingTime(plan, 210), 'Estimated remaining: under 1 min');
    assert.equal(remainingTime(plan, 240), 'Taking longer than estimated');
});

test('hide the estimate until the brief and selected sources are ready', () => {
    assert.equal(estimateResearch('  ', ['web_search'], 0, 0), null);
    assert.equal(estimateResearch('Demand', [], 1, 1), null);
    assert.equal(estimateResearch('Demand', ['web_search', 'uploaded_pdf'], 0, 1), null);
    assert.equal(estimateResearch('Demand', ['prior_report'], 1, 0), null);
});

test('brief complexity and source changes update the range within Planner limits', () => {
    const web = ['web_search'];
    const mixed = [...web, 'uploaded_pdf'];
    const all = [...mixed, 'prior_report', 'database'];
    const brief = 'Compare EV sales in Europe';
    assert.deepEqual(estimateResearch('EV sales', web, 0, 0), { tasks: 3, minMinutes: 1, maxMinutes: 3 });
    assert.deepEqual(estimateResearch(brief, web, 0, 0), { tasks: 4, minMinutes: 2, maxMinutes: 4 });
    assert.deepEqual(estimateResearch(brief, mixed, 1, 0), { tasks: 5, minMinutes: 2, maxMinutes: 5 });
    assert.deepEqual(estimateResearch(brief, all, 1, 1), { tasks: 6, minMinutes: 3, maxMinutes: 6 });
    assert.equal(estimateResearch(brief + '; explain pricing', web, 0, 0).tasks, 5);
    assert.equal(estimateResearch(brief.repeat(10), all, 1, 1).tasks, 6);
});
