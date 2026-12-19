import { ChevronDown } from "lucide-react";

export function Select({
  label,
  value,
  change,
  options,
}: {
  label: string;
  value: string;
  change: (v: string) => void;
  options: Record<string, string>;
}) {
  return (
    <label className="b-select">
      <select aria-label={label} value={value} onChange={(e) => change(e.target.value)}>
        {Object.entries(options).map(([id, name]) => (
          <option key={id} value={id}>
            {name}
          </option>
        ))}
      </select>
      <ChevronDown size={15} />
    </label>
  );
}
