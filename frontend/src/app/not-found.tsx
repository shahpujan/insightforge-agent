import Link from 'next/link';
export default function NotFound() {
    return <div className="empty-state">
    <h1>This page isn’t in your workspace.</h1>
    <p>Return to your intelligence overview to continue.</p>
    <Link href="/" className="button primary">Back to overview</Link>
    </div>;
}
