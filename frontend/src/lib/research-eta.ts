export function estimateResearch(brief: string, sources: readonly string[], pdfCount: number, reportCount: number) {
    const text = brief.trim();
    if (!text || !sources.length ||
        (sources.includes('uploaded_pdf') && !pdfCount) ||
        (sources.includes('prior_report') && !reportCount)) return null;

    const comparison = /\b(compare|comparing|comparison|contrast|versus|vs|differences?)\b/i.test(text);
    const multiPart = text.split(/\s+/).length >= 25 || /[?;]\s*\S/.test(text);
    const tasks = Math.min(6, 3 + sources.length - 1 + Number(comparison) + Number(multiPart));
    return taskEstimate(tasks);
}

export function taskEstimate(tasks: number) {
    // Six completed runs took 73–149s (3 tasks) or 179–199s (4 tasks).
    // One parallel collection round plus sequential stages. Allow an extra
    // 0.5–1 minute per task for evidence processing. Larger runs are provisional.
    const extra = tasks - 3;
    return { tasks, minMinutes: Math.round(1 + extra / 2), maxMinutes: 3 + extra };
}

export function remainingTime(estimate: ReturnType<typeof taskEstimate>, elapsedSeconds: number) {
    const minutes = Math.max(0, elapsedSeconds) / 60;
    const low = Math.ceil(estimate.minMinutes - minutes);
    const high = Math.ceil(estimate.maxMinutes - minutes);
    if (high <= 0) return 'Taking longer than estimated';
    if (high === 1) return 'Estimated remaining: under 1 min';
    return 'Estimated remaining: ' + (low > 0 ? low + '–' : 'up to ') + high + ' min';
}
