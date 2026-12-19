import Image from 'next/image';

/** Shared Option 6 branding; the SVG asset also works outside React. */
export function Logo() {
    return (
        <Image
            src="/brand-logo.svg"
            alt="InsightForge AI — Discover · Connect · Understand"
            width={228}
            height={58}
            className="brand-logo"
            priority
            unoptimized
        />
    );
}
