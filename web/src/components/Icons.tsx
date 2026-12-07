interface IconProps {
  className?: string;
  size?: number;
}

/** Minimal architectural geometric brand mark for swe-agent (20x20 default). */
export function BrandIcon({ className = "", size = 20 }: IconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 20 20"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <rect
        x="2.25"
        y="2.25"
        width="15.5"
        height="15.5"
        rx="4"
        stroke="#18181B"
        strokeWidth="1.5"
      />
      <path
        d="M6.5 7.25L9.5 10L6.5 12.75"
        stroke="#18181B"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M10.75 12.75H13.75"
        stroke="#18181B"
        strokeWidth="1.5"
        strokeLinecap="round"
      />
    </svg>
  );
}

/** Coral-red geometric node mark for Explorer sub-agent (16x16). */
export function ExplorerIcon({ className = "", size = 16 }: IconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <circle cx="8" cy="8" r="2.25" fill="#F43F5E" />
      <circle cx="3" cy="4.25" r="1.4" fill="#F43F5E" />
      <circle cx="13" cy="4.25" r="1.4" fill="#F43F5E" />
      <circle cx="8" cy="13.25" r="1.4" fill="#F43F5E" />
      <path
        d="M4.1 5.05L6.25 6.65M11.9 5.05L9.75 6.65M8 10.25V11.85"
        stroke="#F43F5E"
        strokeWidth="1.35"
        strokeLinecap="round"
      />
    </svg>
  );
}

/** Warm amber geometric starburst mark for Verifier sub-agent (16x16). */
export function VerifierIcon({ className = "", size = 16 }: IconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <path
        d="M8 1.5L9.55 6.45L14.5 8L9.55 9.55L8 14.5L6.45 9.55L1.5 8L6.45 6.45L8 1.5Z"
        fill="#F59E0B"
      />
      <circle cx="12.5" cy="3.5" r="1.1" fill="#F59E0B" />
      <circle cx="3.5" cy="12.5" r="1.1" fill="#F59E0B" />
    </svg>
  );
}
