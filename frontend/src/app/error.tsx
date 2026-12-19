'use client';
export default function ErrorPage({ reset }: {
    error: Error;
    reset: () => void;
}) {
    return <div className="empty-state">
    <h1>Something interrupted this view.</h1>
    <p>Check research progress before submitting another brief.</p>
    <button className="button primary" onClick={reset}>Try again</button>
    </div>;
}


