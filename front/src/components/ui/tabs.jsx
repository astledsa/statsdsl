import * as TabsPrimitive from '@radix-ui/react-tabs';
import { cn } from '@/lib/utils';

export const Tabs = TabsPrimitive.Root;
export const TabsContent = TabsPrimitive.Content;

export function TabsList({ className, ...props }) {
  return <TabsPrimitive.List className={cn(
    'inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-100 p-1', className,
  )} {...props} />;
}

export function TabsTrigger({ className, ...props }) {
  return <TabsPrimitive.Trigger className={cn(
    'rounded-md px-3 py-1.5 text-sm font-medium whitespace-nowrap text-slate-600',
    'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-500',
    'data-[state=active]:bg-white data-[state=active]:text-slate-950 data-[state=active]:shadow-sm',
    className,
  )} {...props} />;
}
