// Add the site brand at the left of the menu bar, where the site's own header has it, and a
// link to the same page in the other language at the right. Both books share chapter paths,
// so the page path carries over. Styles are in site.css.
(function () {
  var bar = document.getElementById("mdbook-menu-bar");
  if (!bar) {
    return;
  }
  var ja = document.documentElement.lang === "ja";
  var root = ja ? "/ja/docs/rhai/" : "/docs/rhai/";
  var deployed = location.pathname.indexOf(root) === 0;
  var site = deployed ? "" : "https://www.conchordal.org";

  var left = bar.querySelector(".left-buttons");
  var brand = document.createElement("a");
  brand.className = "site-brand";
  brand.textContent = "Conchordal";
  brand.href = site + (ja ? "/ja/" : "/");
  left.insertBefore(brand, left.firstChild);

  if (deployed) {
    var right = bar.querySelector(".right-buttons");
    var other = document.createElement("a");
    other.className = "site-nav-link";
    other.textContent = ja ? "English" : "日本語";
    other.href = (ja ? "/docs/rhai/" : "/ja/docs/rhai/") + location.pathname.slice(root.length) + location.hash;
    other.lang = other.hreflang = ja ? "en" : "ja";
    right.insertBefore(other, right.firstChild);
  }
})();

// The theme picker is hidden (site.css). Clear a theme saved before that through the hidden
// default-theme item, which runs mdBook's own reset to the default theme.
(function () {
  var saved = null;
  try {
    saved = localStorage.getItem("mdbook-theme");
  } catch (e) {
    return;
  }
  var reset = document.getElementById("mdbook-theme-default_theme");
  if (saved !== null && reset) {
    reset.click();
  }
})();
