const scenes = ['bears', 'elephants', 'bananas', 'toast', 'garden', 'clock', 'kitchen', 'breakfast'];
const get = id => document.getElementById(id);
const toggle = get('switch').querySelector('input');
let current = 0;

function show(index) {
  current = (index + scenes.length) % scenes.length;
  const scene = scenes[current];
  const flux = current < 4;
  const alternative = flux ? 'Schnell' : 'LD3';
  const baseline = toggle.checked ? alternative : flux ? 'Raw Euler' : 'Raw DDIM';
  get('baseline').textContent = baseline;
  get('model').textContent = flux ? 'FLUX.1-dev' : current < 6 ? 'SD 1.5 · CFG 5' : 'SDXL · CFG 5';
  get('switch').querySelector('span').textContent = 'Use ' + alternative + ' as the baseline';
  const methods = [toggle.checked ? alternative.toLowerCase() : 'raw', 'ours', 'target'];
  document.querySelectorAll('#compare figure').forEach((figure, i) => {
    const image = figure.querySelector('img');
    image.src = 'assets/samples/' + scene + '-' + methods[i] + '.webp';
    image.alt = [baseline, 'Corrected preview', 'Full render'][i] + ' — ' + scene;
    figure.querySelector('small').textContent = (flux ? [4,4,28] : [3,3,60])[i] + ' steps';
  });
  Array.from(get('choices').children).forEach((button, i) =>
    button.setAttribute('aria-pressed', String(i === current)));
}
scenes.forEach((scene, i) => {
  const button = document.createElement('button');
  button.title = 'Compare ' + scene;
  button.setAttribute('aria-label', button.title);
  button.innerHTML = '<img alt="" src="assets/samples/' + scene + '-target.webp">';
  button.onclick = () => show(i);
  get('choices').append(button);
});
get('prev').onclick = () => show(current - 1);
get('next').onclick = () => show(current + 1);
toggle.onchange = () => show(current);
get('switch').hidden = false;
show(0);
