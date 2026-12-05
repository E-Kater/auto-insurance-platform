/* Local Streamlit protocol; no CDN, build step, eval or network requests. */
(() => {
  'use strict';
  const root = document.getElementById('builder');
  let documentState, parameters = [], revision, activeGroup, dirty = false, serial = 0;
  const clone = value => JSON.parse(JSON.stringify(value));
  const uid = () => 'block-' + Date.now().toString(36) + '-' + (++serial);
  function post(type, data = {}) { window.parent.postMessage({isStreamlitMessage: true, type, ...data}, '*'); }
  function height() { post('streamlit:setFrameHeight', {height: Math.ceil(root.getBoundingClientRect().height) + 1}); }
  function normalize(node) {
    node._id = node._id || uid();
    if (node.children) node.children.forEach(normalize);
    return node;
  }
  function locate(id, node = documentState.expression, parent = null) {
    if (node._id === id) return {node, parent};
    for (const child of node.children || []) { const found = locate(id, child, node); if (found) return found; }
    return null;
  }
  function contains(node, id) { return node._id === id || (node.children || []).some(child => contains(child, id)); }
  function nodeCount(node = documentState.expression) { return 1 + (node.children || []).reduce((n, child) => n + nodeCount(child), 0); }
  function element(tag, props = {}, children = []) {
    const el = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (key === 'text') el.textContent = value;
      else if (key === 'class') el.className = value;
      else if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
      else el.setAttribute(key, value);
    }
    children.forEach(child => el.append(child));
    return el;
  }
  function option(value, label) { return element('option', {value, text: label}); }
  function select(options, value, change, className = '', label = '') {
    const el = element('select', {class: className, 'aria-label': label}, options.map(([key, text]) => option(key, text)));
    el.value = String(value); el.addEventListener('change', () => change(el.value)); return el;
  }
  function button(text, title, action, className = '') {
    return element('button', {type: 'button', text, title, 'aria-label': title, class: className, onclick: action});
  }
  function change(mutator, rerender = true) { mutator(); dirty = true; if (rerender) render(); else updateFooter(); }
  function addParameter(id, groupId = activeGroup) {
    if (nodeCount() >= 64) { showError('Можно добавить не более 64 блоков.'); return; }
    const p = parameters.find(item => item.id === id), target = locate(groupId)?.node;
    if (!p || !target?.children) return;
    change(() => target.children.push(normalize({field: p.field, operator: p.operator, value: p.value})));
  }
  function remove(id) {
    const found = locate(id); if (!found?.parent) return;
    change(() => {
      found.parent.children = found.parent.children.filter(child => child._id !== id);
      if (contains(found.node, activeGroup)) activeGroup = found.parent._id;
    });
  }
  function move(id, groupId, beforeId) {
    const from = locate(id), to = locate(groupId);
    if (!from?.parent || !to?.node.children || contains(from.node, groupId) || id === beforeId) return;
    change(() => {
      from.parent.children = from.parent.children.filter(child => child._id !== id);
      const position = to.node.children.findIndex(child => child._id === beforeId);
      to.node.children.splice(position < 0 ? to.node.children.length : position, 0, from.node);
      activeGroup = groupId;
    });
  }
  function dragSource(el, payload) {
    el.draggable = true;
    el.addEventListener('dragstart', event => {
      if (event.target.closest('input,select,button')) { event.preventDefault(); return; }
      event.stopPropagation();
      event.dataTransfer.setData('text/plain', JSON.stringify(payload));
      event.dataTransfer.effectAllowed = payload.parameter ? 'copy' : 'move';
      el.classList.add('dragging');
    });
    el.addEventListener('dragend', () => el.classList.remove('dragging'));
  }
  function dropTarget(el, groupId, beforeId) {
    el.addEventListener('dragover', event => { event.preventDefault(); event.stopPropagation(); el.classList.add('drop-over'); });
    el.addEventListener('dragleave', event => { if (!el.contains(event.relatedTarget)) el.classList.remove('drop-over'); });
    el.addEventListener('drop', event => {
      event.preventDefault(); event.stopPropagation(); el.classList.remove('drop-over');
      let payload;
      try { payload = JSON.parse(event.dataTransfer.getData('text/plain')); } catch { return; }
      if (payload.parameter) {
        const group = locate(groupId)?.node, p = parameters.find(item => item.id === payload.parameter);
        if (!group || !p || nodeCount() >= 64) return;
        change(() => {
          const index = group.children.findIndex(child => child._id === beforeId);
          group.children.splice(index < 0 ? group.children.length : index, 0,
            normalize({field: p.field, operator: p.operator, value: p.value}));
          activeGroup = groupId;
        });
      } else if (typeof payload.node === 'string') move(payload.node, groupId, beforeId);
    });
  }
  function labelFor(node) { return parameters.find(p => p.field === node.field && p.operator === node.operator) || parameters.find(p => p.field === node.field); }
  function expression(node) {
    let text;
    if (node.children) text = '(' + node.children.map(expression).join(node.operator === 'AND' ? ' И ' : ' ИЛИ ') + ')';
    else {
      const p = labelFor(node);
      text = `${p?.label || node.field} ${node.operator === 'in_window' ? 'в окне' : node.operator.replace('==', '=')} ${node.value} ${p?.unit || ''}`.trim();
    }
    return node.negate ? 'НЕ ' + text : text;
  }
  function leaf(node, parentId, index) {
    const p = labelFor(node);
    const row = element('div', {class: 'condition', 'data-node-id': node._id}, [element('span', {class: 'grip', text: '⠿'}), element('span', {class: 'field', text: p?.label || node.field})]);
    dragSource(row, {node: node._id}); dropTarget(row, parentId, node._id);
    if (node.field === 'time_window') {
      row.append(element('input', {class: 'window', type: 'text', value: node.value, 'aria-label': 'Ночное окно HH:MM-HH:MM', onchange: event => change(() => {node.value = event.target.value;}, false)}));
    } else {
      const operators = p?.options ? ['==', '!='] : node.field === 'crash' ? ['>'] : ['>', '>=', '<', '<=', '==', '!='];
      row.append(select(operators.map(op => [op, op === '==' ? '=' : op]), node.operator, value => change(() => {node.operator = value;}), 'operator', 'Оператор: ' + p.label));
      if (p?.options) row.append(select(p.options.map(value => [value, value]), node.value, value => change(() => {node.value = value;}, false), '', p.label));
      else row.append(element('input', {type: 'number', step: p?.step || 0.01, value: node.value, 'aria-label': 'Порог: ' + p.label,
        onchange: event => change(() => {node.value = event.target.value === '' ? null : Number(event.target.value);}, false)}));
      if (p?.unit) row.append(element('span', {class: 'unit', text: p.unit}));
    }
    row.append(button('НЕ', 'Инвертировать условие', () => change(() => {node.negate = !node.negate;}), 'negate' + (node.negate ? ' negated' : '')));
    const siblings = locate(parentId).node.children;
    const up = button('Выше', 'Переместить условие выше', () => move(node._id, parentId, siblings[index - 1]?._id), 'tiny'); up.disabled = index === 0;
    row.append(up, button('×', 'Удалить условие', () => remove(node._id), 'remove'));
    return row;
  }
  function groupView(node, isRoot = false) {
    const box = element('section', {class: 'group' + (node._id === activeGroup ? ' active' : ''), 'data-group-id': node._id, 'aria-label': 'Группа условий'});
    const head = element('div', {class: 'group-head'}, [
      element('span', {class: 'grip', text: '⠿'}),
      select([['AND', 'И · все'], ['OR', 'ИЛИ · любое']], node.operator, value => change(() => {node.operator = value;}), 'logic', 'Логика группы'),
      button('НЕ', 'Инвертировать группу', () => change(() => {node.negate = !node.negate;}), 'tiny' + (node.negate ? ' negated' : '')),
      element('span', {class: 'group-label', text: isRoot ? 'Основная группа' : 'Вложенная группа'}),
      button('Выбрать', 'Добавлять параметры в эту группу', () => {activeGroup = node._id; render();}, 'tiny')
    ]);
    if (!isRoot) { dragSource(head, {node: node._id}); head.append(button('×', 'Удалить группу', () => remove(node._id), 'remove')); }
    const children = element('div', {class: 'group-children'});
    node.children.forEach((child, index) => children.append(child.children ? groupView(child) : leaf(child, node._id, index)));
    const drop = element('div', {class: 'dropzone', text: 'Перетащите параметр или готовый блок сюда', 'data-drop-group': node._id});
    dropTarget(drop, node._id); dropTarget(box, node._id); children.append(drop);
    const actions = element('div', {class: 'group-actions'}, [button('Добавить группу', 'Добавить вложенную группу И/ИЛИ', () => {
      if (nodeCount() >= 64) { showError('Можно добавить не более 64 блоков.'); return; }
      change(() => {const nested = normalize({operator: 'AND', children: []}); node.children.push(nested); activeGroup = nested._id;});
    }, 'tiny')]);
    box.append(head, children, actions); return box;
  }
  function updateFooter() {
    root.querySelector('.expression').textContent = expression(documentState.expression);
    root.querySelector('.status').textContent = dirty ? 'Есть изменения. Нажмите «Найти события».' : 'Выражение применено';
    height();
  }
  function showError(text) { root.querySelector('.error').textContent = text; height(); }
  function submit() {
    let empty = false;
    function inspect(node) { if (node.children) { if (!node.children.length) empty = true; node.children.forEach(inspect); } }
    inspect(documentState.expression);
    if (empty) { showError('Добавьте условие в каждую группу или удалите пустые группы.'); return; }
    if (!documentState.name.trim()) { showError('Введите название события.'); return; }
    if (!Number.isInteger(documentState.min_duration_sec) || documentState.min_duration_sec < 0 || documentState.min_duration_sec > 600) {
      showError('Длительность: целое число от 0 до 600 секунд.'); return;
    }
    dirty = false; updateFooter(); showError('');
    post('streamlit:setComponentValue', {value: {document: clone(documentState), revision, submission_id: uid()}, dataType: 'json'});
  }
  function render() {
    root.replaceChildren();
    const nameInput = element('input', {type: 'text', value: documentState.name, maxlength: 100, 'aria-label': 'Название события',
      oninput: event => change(() => {documentState.name = event.target.value;}, false)});
    const durationInput = element('input', {type: 'number', min: 0, max: 600, step: 1, value: documentState.min_duration_sec, 'aria-label': 'Минимальная длительность, секунд',
      onchange: event => change(() => {documentState.min_duration_sec = event.target.value === '' ? null : Number(event.target.value);}, false)});
    const toolbar = element('div', {class: 'toolbar'}, [
      element('label', {class: 'name', text: 'Название события'}, [nameInput]),
      element('label', {class: 'duration', text: 'Держится, с'}, [durationInput]),
      element('label', {text: 'Важность'}, [select([['low', 'Низкая'], ['medium', 'Средняя'], ['high', 'Высокая']], documentState.severity, value => change(() => {documentState.severity = value;}, false), '', 'Важность события')])
    ]);
    const list = element('div', {class: 'palette-list'});
    parameters.forEach(p => {
      const item = element('div', {class: 'parameter', 'data-parameter': p.id}, [element('span', {class: 'grip', text: '⠿'}), element('span', {text: p.label}),
        button('+', 'Добавить: ' + p.label, () => addParameter(p.id), 'add')]);
      dragSource(item, {parameter: p.id}); list.append(item);
    });
    const palette = element('aside', {class: 'palette'}, [element('p', {class: 'eyebrow', text: 'Доступные параметры'}),
      element('p', {class: 'hint', text: 'Перетащите в группу или нажмите +. Выбранная группа выделена синим.'}), list]);
    const canvas = element('div', {class: 'canvas'}, [element('div', {class: 'canvas-top'}, [element('p', {class: 'eyebrow', text: 'Логика события'}), element('span', {class: 'counter', text: nodeCount() + ' / 64 блока'})]), groupView(documentState.expression, true)]);
    const footer = element('div', {class: 'footer'}, [element('div', {class: 'expression', 'aria-label': 'Собранное выражение'}), element('div', {class: 'error', role: 'alert'}),
      element('div', {class: 'footer-actions'}, [button('Найти события', 'Применить логическое выражение', submit, 'primary'), element('span', {class: 'status', role: 'status'})])]);
    root.append(element('div', {class: 'shell'}, [toolbar, element('div', {class: 'workspace'}, [palette, canvas]), footer]));
    updateFooter(); requestAnimationFrame(height);
  }
  window.addEventListener('message', event => {
    if (event.source !== window.parent || event.data.type !== 'streamlit:render') return;
    const args = event.data.args;
    parameters = args.parameters;
    if (!documentState || args.revision !== revision) {
      revision = args.revision; documentState = clone(args.document);
      if (!documentState.expression.children) documentState.expression = {operator: 'AND', children: [documentState.expression]};
      normalize(documentState.expression); activeGroup = documentState.expression._id; dirty = false; render();
    }
  });
  new ResizeObserver(height).observe(root);
  post('streamlit:componentReady', {apiVersion: 1});
})();
