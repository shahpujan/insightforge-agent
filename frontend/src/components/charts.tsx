'use client';
import { ResponsiveContainer, BarChart, Bar, Cell, XAxis, YAxis, CartesianGrid, Tooltip, LineChart, Line } from 'recharts';
import type { ReportSummary } from '@/lib/types';
import { retention } from '@/lib/mock-data';

// Explicit SVG colours avoid CSS-variable parsing differences in Recharts.
// Keep these in sync with the matching theme roles in globals.css.
const chartColours = {
    primary: '#00897B',
    secondary: '#68AFA7',
    grid: '#E4EBE9',
    label: '#6D827F',
};
export function ActivityChart({reports}: {reports: ReportSummary[]}) {
    const dailyTotals = reports.map(r => ({day: r.run_id.slice(0,5), total: r.verification_summary?.total_checked ?? null}));
    return (
        <div className="chart activity-chart" role="img" aria-label="Claims checked per research run.">
            <ResponsiveContainer width="100%" height="100%">
                <BarChart data={dailyTotals} margin={{ top: 16, right: 8, left: -24, bottom: 0 }} barCategoryGap="28%">
                    <CartesianGrid vertical={false} stroke={chartColours.grid} />
                    <XAxis dataKey="day" axisLine={false} tickLine={false} tick={{ fill: chartColours.label, fontSize: 12 }} dy={10} />
                    <YAxis axisLine={false} tickLine={false} tick={{ fill: chartColours.label, fontSize: 12 }} />
                    <Tooltip cursor={{ fill: '#F0F7F5' }} />
                    <Bar dataKey="total" name="Checked claims" radius={[5, 5, 0, 0]}>
                        {dailyTotals.map((day, index) => (
                            <Cell key={day.day} fill={index === dailyTotals.length - 1 ? '#087F70' : '#BFDFD9'} />
                        ))}
                    </Bar>
                </BarChart>
            </ResponsiveContainer>
        </div>
    );
}
export function RetentionChart() {
    return <div className="chart" role="img" aria-label="Synthetic retention 2022 to 2026: domestic 88 to 91 percent; international 83 to 88 percent.">
    <ResponsiveContainer width="100%" height="100%">
    <LineChart data={retention} margin={{ top: 15, right: 20, left: -10, bottom: 5 }}>
    <CartesianGrid vertical={false} stroke={chartColours.grid}/>
    <XAxis dataKey="year" axisLine={false} tickLine={false} tick={{ fill: chartColours.label }}/>
    <YAxis domain={[80, 95]} unit="%" axisLine={false} tickLine={false} tick={{ fill: chartColours.label }}/>
    <Tooltip />
    <Line type="monotone" dataKey="domestic" name="Domestic" stroke={chartColours.secondary} strokeWidth={2}/>
    <Line type="monotone" dataKey="international" name="International" stroke={chartColours.primary} strokeWidth={3}/>
    </LineChart>
    </ResponsiveContainer>
    </div>;
}


