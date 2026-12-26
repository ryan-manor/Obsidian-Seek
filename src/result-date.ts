// The date on a result row. Display only: ranking and before:/after: stay strict (recencyDate).

import { parseDateMs, recencyDate } from './fusion';
import type { ChunkMetadata } from './types';

export interface ResultDate { label: string; date: string }

function isoDay(d: Date): string {
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

// The YYYY-MM-DD in a property value, as written; going through a Date can shift it by a day (a
// UTC-midnight timestamp). Nothing looser: Date.parse reads "Chapter 3" as 2001-03-01.
function propertyDay(raw: string | null): string {
    const day = /\d{4}-\d{2}-\d{2}/.exec(raw ?? '')?.[0] ?? '';
    return parseDateMs(day) === null ? '' : day;
}

// The chosen date property, labelled with its own name, else the file's modified date. `modified` is
// a real instant, so it shows as the local day.
export function resultDate(metadata: ChunkMetadata | undefined, createdProp: string): ResultDate | null {
    const chunk = { metadata };
    const day = propertyDay(recencyDate(chunk, 'created', createdProp));
    if (day) return { label: createdProp, date: day };
    const ms = parseDateMs(recencyDate(chunk, 'modified'));
    return ms === null ? null : { label: 'modified', date: isoDay(new Date(ms)) };
}
