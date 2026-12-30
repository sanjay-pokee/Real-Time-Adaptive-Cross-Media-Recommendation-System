/** The age a title is meant for, as film and TV ratings put it: "13+". */
export default function MaturityBadge({ minAge }) {
  const age = Number(minAge);
  if (minAge === '' || minAge == null || !Number.isFinite(age)) return null;
  return <span className="chip" title={age ? `Suitable from age ${age}` : 'Suitable for all ages'}>{age ? `${age}+` : 'All ages'}</span>;
}
