// Inline stroke icons on a 16px grid. Stroke width follows the weight of the
// text beside them: 1.5 for 300-400, 1.75 for 500 (the default here, since
// most sit in buttons), 2 for 600. Decorative: name the button, not the icon.
function Icon({ size = 16, stroke = 1.75, className, children, ...rest }) {
  return (
    <svg
      className={className} width={size} height={size} viewBox="0 0 16 16" fill="none"
      stroke="currentColor" strokeWidth={stroke} strokeLinecap="round" strokeLinejoin="round"
      aria-hidden="true" {...rest}
    >
      {children}
    </svg>
  )
}

export const PlayIcon     = p => <Icon {...p}><path d="M4.5 3.2v9.6L12.5 8z" /></Icon>
export const CheckIcon    = p => <Icon {...p}><path d="M3 8.5l3.2 3L13 4.5" /></Icon>
export const CloseIcon    = p => <Icon {...p}><path d="M4 4l8 8M12 4l-8 8" /></Icon>
export const ChevronIcon  = p => <Icon {...p}><path d="M4 6l4 4 4-4" /></Icon>
export const ArrowIcon    = p => <Icon {...p}><path d="M3 8h10M9 4l4 4-4 4" /></Icon>
export const MenuIcon     = p => <Icon {...p}><path d="M2 4h12M2 8h12M2 12h12" /></Icon>
export const DownloadIcon = p => <Icon {...p}><path d="M8 2.5v7.5M4.8 7L8 10.2 11.2 7M2.5 13.5h11" /></Icon>
export const ExpandIcon   = p => <Icon {...p}><path d="M9.5 2.5h4v4M13.5 2.5L9 7M6.5 13.5h-4v-4M2.5 13.5L7 9" /></Icon>
export const CollapseIcon = p => <Icon {...p}><path d="M13 7H9V3M9 7l4.5-4.5M3 9h4v4M7 9l-4.5 4.5" /></Icon>
export const UserIcon     = p => <Icon {...p}><circle cx="8" cy="5.5" r="2.8" /><path d="M2.5 14c.4-3 2.6-4.8 5.5-4.8s5.1 1.8 5.5 4.8" /></Icon>
export const ChatIcon     = p => <Icon {...p}><path d="M2.5 3.5h11v7.5H7l-3 2.5V11H2.5z" /></Icon>
export const SpinnerIcon  = ({ className, ...p }) => <Icon className="spin" {...p}><path d="M8 1.8A6.2 6.2 0 1 1 1.8 8" /></Icon>
