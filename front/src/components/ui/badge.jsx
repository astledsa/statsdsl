import { cn } from '@/lib/utils';

export function Badge({ className, ...props }) {
  return <span data-slot="badge" className={cn(
    'inline-flex shrink-0 items-center rounded-md border px-2 py-0.5 text-xs font-medium', className,
  )} {...props} />;
}
