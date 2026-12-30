export default function Avatar({ user, className = 'h-9 w-9 text-xs' }) {
  return (
    <span className={`mx-1 inline-flex flex-none items-center justify-center rounded-full font-bold text-white ${className}`} style={{ background: user.accent }} title={user.label}>
      {user.initials}
    </span>
  );
}
