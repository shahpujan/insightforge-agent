'use client';
import { useEffect, useState } from 'react';
import { Plus, Pause, Play, Pencil, Trash2, Bell, CalendarDays, Eye } from 'lucide-react';
import { Badge, Panel, PageHeading, Modal } from '@/components/ui';
import { watchlistService as service, type WatchItem, type WatchAlert } from '@/lib/services';

function localTime(value: string) {
    return new Date(value).toLocaleString(undefined, {dateStyle: 'medium', timeStyle: 'short'});
}

export default function WatchlistPage() {
    const [topics, setTopics] = useState<WatchItem[]>([]);
    const [alerts, setAlerts] = useState<WatchAlert[]>([]);
    const [running, setRunning] = useState(false);
    const [loading, setLoading] = useState(true);
    const [loadError, setLoadError] = useState('');
    const [busy, setBusy] = useState(false);
    const [revision, refresh] = useState(0);
    const [editing, setEditing] = useState<WatchItem | null>(null);
    const [adding, setAdding] = useState(false);
    const [title, setTitle] = useState('');
    const [cadence, setCadence] = useState<WatchItem['schedule_frequency']>('weekly');
    const [slack, setSlack] = useState(false);
    const [error, setError] = useState('');
    const [remove, setRemove] = useState<WatchItem | null>(null);
    const [selected, setSelected] = useState('');
    const [alertId, setAlertId] = useState('');

    // Refresh scheduled changes without restarting research or polling after navigation.
    useEffect(() => {
        const controller = new AbortController();
        const {signal} = controller;
        let timer: ReturnType<typeof setTimeout>;
        async function load() {
            try {
                const [list, feed] = await Promise.all([service.list(signal), service.alerts(signal)]);
                if (signal.aborted) return;
                setTopics(list.items);
                setRunning(list.scheduler_running);
                setAlerts(feed);
                setLoadError('');
            } catch (err) {
                if (!signal.aborted) setLoadError(err instanceof Error ? err.message : 'Could not load watchlist.');
            } finally {
                if (!signal.aborted) {
                    setLoading(false);
                    timer = setTimeout(load, 30000);
                }
            }
        }
        load();
        return () => { controller.abort(); clearTimeout(timer); };
    }, [revision]);

    async function update(action: () => Promise<Response>) {
        if (busy) return;
        setBusy(true);
        setError('');
        try {
            await action();
            setAdding(false);
            setRemove(null);
            refresh(n => n + 1);
        } catch (err) {
            setError(err instanceof Error ? err.message : 'Could not update watchlist.');
        } finally {
            setBusy(false);
        }
    }
    function edit(topic?: WatchItem) {
        setEditing(topic || null);
        setTitle(topic?.topic || '');
        setCadence(topic?.schedule_frequency || 'weekly');
        setSlack(topic?.slack_configured ?? false);
        setError('');
        setAdding(true);
    }
    function save() {
        if (!title.trim()) return setError('Enter a research topic.');
        update(() => service.save(editing?.watchlist_id, {
            topic: title.trim(), schedule_frequency: cadence,
            ...(slack !== editing?.slack_configured && {slack_enabled: slack})
        }));
    }
    const chosen = topics.find(t => t.watchlist_id === selected) ?? topics[0];
    const latest = alerts.find(a => a.watchlist_id === chosen?.watchlist_id);
    const comparison = alerts.find(a => a.alert_id === alertId && a.watchlist_id === chosen?.watchlist_id)
        ?? (latest && latest.current_run_id === chosen?.last_successful_run_id ? latest : undefined);
    const message = error && <p className="error-message" role="alert">{error}</p>;
    return <>
    <PageHeading eyebrow="STAY AHEAD OF THE SIGNAL" title="Intelligence that keeps watch." description="Follow the topics that matter. See what changed, and why it matters." action={<button className="button primary" onClick={() => edit()}>
        <Plus size={17}/>Add topic</button>}/>
    <div className="demo-banner">
    <CalendarDays size={16}/>
    <span>{loading ? 'Loading watchlist…' : loadError || (running ? 'Scheduling active · All times local' : 'Scheduler off · Topics are saved but will not run until scheduling starts.')}</span>
    </div>
    {!adding && !remove && message}
    <Panel title="Your watchlist" subtitle={topics.filter(t => t.is_active).length + ' active topics'}>
    <div className="table-scroll">
    <table>
    <thead>
    <tr>
    <th>Research topic</th>
    <th>Status</th>
    <th>Last run</th>
    <th>Next run</th>
    <th>Cadence</th>
    <th>
    <span className="sr-only">Actions</span>
    </th>
    </tr>
    </thead>
    <tbody>
        {topics.map(t => <tr key={t.watchlist_id} className={chosen === t ? 'selected-row' : ''}>
        <td><button className="topic-button" onClick={() => { setSelected(t.watchlist_id); setAlertId(''); }}>
            <Eye size={17}/>{t.topic}</button></td>
        <td><Badge tone={t.is_active ? 'green' : 'neutral'}>{t.is_running ? 'Running' : t.is_active ? 'Active' : 'Paused'}</Badge></td>
        <td>{t.last_run ? localTime(t.last_run) : 'Not run yet'}</td>
        <td>{t.is_active ? localTime(t.next_run) : 'Paused'}</td>
        <td>{t.schedule_frequency === 'daily' ? 'Daily' : 'Weekly'}</td>
        <td><div className="table-actions">
            <button disabled={busy || t.is_running} className="icon-button" aria-label={'Edit ' + t.topic} onClick={() => edit(t)}><Pencil size={15}/></button>
            <button disabled={busy || t.is_running} className="icon-button" aria-label={(t.is_active ? 'Pause ' : 'Resume ') + t.topic}
                onClick={() => update(() => service.save(t.watchlist_id, {is_active: !t.is_active}))}>
                {t.is_active ? <Pause size={15}/> : <Play size={15}/>}
            </button>
            <button disabled={busy || t.is_running} className="icon-button" aria-label={'Remove ' + t.topic} onClick={() => {setError(''); setRemove(t);}}><Trash2 size={15}/></button>
        </div></td></tr>)}
    </tbody></table></div>
    {!loading && !loadError && !topics.length && <div className="empty-state">
        <Eye size={30}/><h3>Start watching your next big question.</h3>
        <p>Add a topic to monitor daily or weekly.</p>
        <button className="button" onClick={() => edit()}>Add your first topic</button>
    </div>}
    </Panel>
    <div className="watch-grid">
    <Panel title="What changed?" subtitle={chosen?.topic || 'Select a topic to inspect changes'}
        action={comparison && <Badge>{localTime(comparison.created_at)}</Badge>}>
        {comparison ? <div className="changes">
            {(['added', 'changed', 'removed'] as const).map(kind =>
                comparison[`${kind}_findings`].map((finding, i) =>
                    <div className={'change ' + kind} key={kind + i}>
                        <b>{kind === 'added' ? '+' : kind === 'removed' ? '−' : '↔'}</b>
                        <div><Badge tone={kind === 'added' ? 'green' : kind === 'changed' ? 'violet' : 'neutral'}>{kind.toUpperCase()}</Badge>
                        <p>{finding}</p></div>
                    </div>))}
        </div> : <div className="empty-state"><CalendarDays size={28}/>
            <h3>{chosen?.last_successful_run_id ? 'No changes recorded for the latest report' : 'No comparison yet'}</h3>
            <p>The first successful report sets the baseline for future comparisons.</p>
        </div>}
    </Panel>
    <Panel title="Signal feed" subtitle="Recent changes across your monitored topics" action={<Bell size={18}/>}>
        {!alerts.length && <p className="muted">{loading ? 'Loading…' : loadError || 'No alerts yet.'}</p>}
        {alerts.map(a => <div className="alert-item" key={a.alert_id}>
            <Badge tone={a.is_read ? 'neutral' : 'amber'}>{a.is_read ? 'READ' : 'NEW'}</Badge>
            <small>{localTime(a.created_at)}</small>
            <h3><button className="topic-button" onClick={() => {
                setSelected(a.watchlist_id); setAlertId(a.alert_id);
                if (!a.is_read) update(() => service.read(a.alert_id));
            }}>{topics.find(t => t.watchlist_id === a.watchlist_id)?.topic || 'View comparison'}</button></h3>
            <p>{a.added_findings.length} added · {a.changed_findings.length} changed · {a.removed_findings.length} removed</p>
        </div>)}
    </Panel>
    </div>
        {adding && <Modal title={editing ? 'Edit watched topic' : 'Add a research topic'} onClose={() => setAdding(false)}>
        <form onSubmit={e => { e.preventDefault(); save(); }}>
        <label className="field-label" htmlFor="topic-title">Topic</label>
        <input autoFocus id="topic-title" value={title} maxLength={500} onChange={e => setTitle(e.target.value)} placeholder="e.g. International student mobility"/>
        <label className="field-label" htmlFor="cadence">Research cadence</label>
        <select id="cadence" value={cadence} onChange={e => setCadence(e.target.value === 'daily' ? 'daily' : 'weekly')}>
            <option value="daily">Daily</option><option value="weekly">Weekly</option>
        </select>
        <label className="micro-copy"><input type="checkbox" checked={slack} onChange={e => setSlack(e.target.checked)}/> Notify Slack when findings change</label>
        {message}
        <button disabled={busy} className="button primary full" type="submit">{editing ? 'Save changes' : 'Add topic'}</button>
        </form></Modal>}
        {remove && <Modal title="Remove this topic?" onClose={() => setRemove(null)}>
            <p className="dialog-copy">Remove “{remove.topic}” and its alerts from your watchlist?</p>
            {message}
            <div className="toolbar-actions">
                <button className="button" onClick={() => setRemove(null)}>Cancel</button>
                <button disabled={busy} className="button danger" onClick={() => update(() => service.remove(remove.watchlist_id))}>Remove topic</button>
            </div>
        </Modal>}
    </>;
}


