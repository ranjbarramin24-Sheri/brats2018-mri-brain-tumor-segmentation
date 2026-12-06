const fold = document.getElementById('sample-fold');
const group = document.getElementById('sample-group');
const count = document.getElementById('sample-count');
const cards = [...document.querySelectorAll('.sample')];

function showSelection() {
  let visible = 0;
  for (const card of cards) {
    const sameFold = fold.value === 'all' || card.dataset.fold === fold.value;
    const sameGroup = group.value === 'all' || card.dataset.group === group.value;
    card.hidden = !(sameFold && sameGroup);
    if (!card.hidden) visible += 1;
  }
  count.value = `${visible} of ${cards.length} examples`;
}

fold.addEventListener('change', showSelection);
group.addEventListener('change', showSelection);
showSelection();
