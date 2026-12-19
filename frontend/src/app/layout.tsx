import type { Metadata } from 'next';
import { Shell } from '@/components/shell';
import './globals.css';
export const metadata: Metadata = { title: 'InsightForge AI · Intelligence workspace', description: 'Strategic and market intelligence. Research reports and source verification.' };
export default function RootLayout({ children }: {
    children: React.ReactNode;
}) {
    return <html lang="en">
    <body>
    <Shell>
    {children}
    </Shell>
    </body>
    </html>;
}


