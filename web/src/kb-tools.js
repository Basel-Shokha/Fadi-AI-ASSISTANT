// Exact lookups in the knowledge base's structured tables, offered to FadiGemini as tools.
// Each returns {text, hits}: text is what the model reads, hits are listed as sources under the answer.

export const KB_FUNCTIONS = [
  {
    name: 'get_food_nutrients',
    description: 'Exact nutrition per 100 g from USDA FoodData Central (energy, protein, carbohydrate, fat, fibre, sugars, minerals, vitamins, caffeine) for foods matching a name, e.g. "chicken breast roasted", "banana", "oats".',
    parameters: { type: 'object', properties: { food: { type: 'string' } }, required: ['food'] },
  },
  {
    name: 'get_exercise',
    description: 'Exercise database entry: primary/secondary muscles, movement pattern, joints, force, equipment, execution cues and programming, e.g. "Romanian deadlift".',
    parameters: { type: 'object', properties: { exercise: { type: 'string' } }, required: ['exercise'] },
  },
  {
    name: 'get_olympic_results',
    description: 'Olympic medallists 1896-2016 for an event (e.g. "Athletics Men\'s Marathon") optionally filtered by year.',
    parameters: { type: 'object', properties: { event: { type: 'string' }, year: { type: 'integer' } }, required: ['event'] },
  },
];

const words = (s) => (String(s).toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => w.length > 1);

/** LIKE-AND match on all words; best (shortest) names first. */
function likeAll(db, table, col, q, limit, extraSql = '', extraArgs = []) {
  const ws = words(q).slice(0, 6);
  if (!ws.length) return [];
  const where = ws.map(() => `lower(${col}) LIKE ?`).join(' AND ');
  return db.selectObjects(`SELECT * FROM ${table} WHERE ${where} ${extraSql} ORDER BY length(${col}) LIMIT ${limit}`,
    [...ws.map((w) => `%${w}%`), ...extraArgs]);
}

export function runKbTool(db, name, args, start = 1) {
  if (name === 'get_food_nutrients') {
    const rows = likeAll(db, 'foods', 'name', args.food, 5);
    if (!rows.length) return { text: 'No matching food.', hits: [] };
    const hits = rows.map((r) => ({ id: `food:${r.fdc_id}`, title: r.name, citation: `USDA FoodData Central: ${r.name}`, url: `https://fdc.nal.usda.gov/food-details/${r.fdc_id}/nutrients` }));
    const text = rows.map((r, i) => `[${start + i}] ${r.name} (${r.category}) per 100 g: ${Object.entries(JSON.parse(r.nutrients)).map(([k, v]) => `${k}=${v}`).join(', ')}`).join('\n');
    return { text, hits };
  }
  if (name === 'get_exercise') {
    const rows = likeAll(db, 'exercises', 'name', args.exercise, 3);
    if (!rows.length) return { text: 'No matching exercise.', hits: [] };
    const hits = rows.map((r) => ({ id: `ex:${r.id}`, title: r.name, citation: `free-exercise-db: ${r.name}`, url: 'https://github.com/yuhonas/free-exercise-db' }));
    const text = rows.map((r, i) => `[${start + i}] ${r.name}: category ${r.category}, mechanic ${r.mechanic}, force ${r.force}, equipment ${r.equipment}; pattern ${r.movement_pattern} (${r.joint_actions}); joints ${r.joints}; primary ${r.primary_muscles}; secondary ${r.secondary_muscles}; cues ${JSON.parse(r.instructions).join(' ')}; programming ${r.prescription}`).join('\n');
    return { text, hits };
  }
  if (name === 'get_olympic_results') {
    const extra = args.year ? 'AND year = ?' : '';
    const rows = likeAll(db, 'olympic_results', 'event', args.event, 40, extra, args.year ? [args.year] : []);
    if (!rows.length) return { text: 'No matching Olympic event (data covers 1896-2016).', hits: [] };
    const hit = { id: `oly:${args.event}:${args.year || ''}`, title: `Olympic results: ${rows[0].event}`, citation: 'Olympic history dataset 1896-2016 (Sports-Reference, CC0)', url: 'https://github.com/rfordatascience/tidytuesday/tree/master/data/2021/2021-07-27' };
    const text = `[${start}] ` + rows.map((r) => `${r.games} ${r.event}: ${r.medal} - ${r.athlete} (${r.team})`).join('; ');
    return { text, hits: [hit] };
  }
  return { text: `Unknown tool ${name}`, hits: [] };
}
