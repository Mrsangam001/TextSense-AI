export const MAX_ROWS = 200;
export const MAX_UPLOAD = 1024 * 1024;
export const MAX_TEXT = 5000;

export function parsePreview(text) {
  if (text.startsWith('\ufeff')) text = text.slice(1);
  const records = [];
  let row = [];
  let field = '';
  let state = 'start';
  function pushField() {
    row.push(field);
    field = '';
    state = 'start';
  }
  function pushRow() {
    pushField();
    if (row.length > 1 || row[0] !== '') records.push(row);
    row = [];
  }

  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    if (state === 'quoted') {
      if (char === '"' && text[i + 1] === '"') {
        field += '"';
        i += 1;
      } else if (char === '"') {
        state = 'closed';
      } else {
        field += char;
      }
    } else if (char === ',') {
      pushField();
    } else if (char === '\n' || char === '\r') {
      if (char === '\r' && text[i + 1] === '\n') i += 1;
      pushRow();
    } else if (state === 'closed') {
      throw new Error('Unexpected character after a quoted CSV field.');
    } else if (char === '"' && state === 'start') {
      state = 'quoted';
    } else {
      field += char;
      state = 'plain';
    }
  }
  if (state === 'quoted') throw new Error('A CSV field has an unclosed quote.');
  if (row.length || field || state !== 'start') pushRow();

  const headers = records.shift()?.map((value) => value.trim()) || [];
  const keys = headers.map((value) => value.toLowerCase());
  if (!keys.includes('text')) throw new Error('The CSV must have a column named text.');
  if (keys.some((key) => key === '') || new Set(keys).size !== keys.length) {
    throw new Error('CSV column names must be unique and nonempty.');
  }
  if (!records.length || records.length > MAX_ROWS) throw new Error('Upload between 1 and 200 data rows.');
  const textColumn = keys.indexOf('text');
  records.forEach((record, index) => {
    const number = index + 1;
    if (record.length !== headers.length) throw new Error('Data row ' + number + ' does not match the header width.');
    const value = record[textColumn].trim();
    if (!value) throw new Error('Data row ' + number + ' is missing text.');
    if (Array.from(value).length > MAX_TEXT) throw new Error('Data row ' + number + ' exceeds 5,000 characters.');
  });
  return { headers, records, textColumn };
}

function escapeCell(value) {
  let text = String(value ?? '');
  if (/^[\t\r\n]|^\s*[=+@-]/u.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}

export function resultCsv(preview, predictions) {
  const headers = [...preview.headers];
  function uniqueHeader(base) {
    let name = base;
    let suffix = 2;
    while (headers.some((header) => header.toLowerCase() === name)) {
      name = base + '_' + suffix;
      suffix += 1;
    }
    headers.push(name);
  }
  ['predicted_label', 'confidence', 'inference_ms', 'class_probabilities'].forEach(uniqueHeader);
  const rows = preview.records.map((row, index) => {
    const prediction = predictions[index];
    return [...row, prediction.label, prediction.confidence.toFixed(6),
      prediction.inference_ms.toFixed(2), JSON.stringify(prediction.probabilities)];
  });
  return [headers, ...rows].map((row) => row.map(escapeCell).join(',')).join('\r\n');
}
