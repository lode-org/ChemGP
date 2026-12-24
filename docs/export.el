;; Setup Package Manager (to fetch ox-rst automatically)
(require 'package)
(add-to-list 'package-archives '("melpa" . "https://melpa.org/packages/") t)
(package-initialize)

;; Ensure ox-rst is present
(unless (package-installed-p 'ox-rst)
  (package-refresh-contents)
  (package-install 'ox-rst))

(require 'ox-rst)
(require 'ox-publish)

(defun chemgp-manual-link (text backend _info)
  "Point relative links in the exported manual at the rendered pages."
  (if (eq backend 'rst)
      (replace-regexp-in-string
       "<\\([[:alnum:]_./-]+\\)\\.rst\\(#[^>]+\\)?>" "<\\1.html\\2>" text)
    text))

(add-to-list 'org-export-filter-link-functions #'chemgp-manual-link)

;; Define the Publishing Project
(setq org-publish-project-alist
      '(("sphinx-rst"
         :base-directory "./orgmode/"
         :base-extension "org"
         :publishing-directory "./source/"
         :publishing-function org-rst-publish-to-rst
         :recursive t
         :headline-levels 4)))

;; Run the publish
(org-publish "sphinx-rst" t)
(copy-file "orgmode/references.bib" "source/references.bib" t)
