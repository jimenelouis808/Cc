"""Cables de carbono magnéticos sobre un superconductor Ising: ¿hay Majoranas?

Reutiliza de tbkit la estructura, el modelo π y el Hubbard de campo medio (el magnetismo
de la cinta) y añade lo que falta:

* ``wire``            la cinta: estructura, magnetismo, bandas y punto de Fermi;
* ``superconductor``  el metal superconductor (NbSe2, MoS2, WS2) y el salto carbono-metal;
* ``proximity``       el apareamiento inducido, versión rápida de una banda;
* ``nambu``           todos los orbitales y espines: fase topológica, gap y cinta átomo a átomo;
* ``wall``            una cinta finita con dos tramos de distinto nivel de Fermi;
* ``tasks``           cada cálculo como una función (los usan la ventana y los guiones);
* ``app``             la ventana ``tbkit-majorana``; sus textos de ayuda, en ``ayuda``.

Ecuaciones, supuestos y límites: ``docs/MAJORANA.md``.
"""
