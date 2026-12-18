# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Tests for deprecation helpers."""

import acoular as ac
from acoular.deprecation import deprecated_alias

import pytest
from traits.api import Float, HasTraits

NO_EFFECT = 'has no effect'


def test_removed_trait_warns_on_init_and_set_without_effect():
    with pytest.warns(DeprecationWarning, match=f"'unit_mult'.*{NO_EFFECT}"):
        bf = ac.BeamformerCMF(unit_mult=2e9)
    digest = bf.digest
    with pytest.warns(DeprecationWarning, match=f"'unit_mult'.*{NO_EFFECT}"):
        bf.unit_mult = 3e9
    assert bf.digest == digest


def test_removed_trait_warns_on_get_and_returns_default():
    bf = ac.BeamformerCMF()
    with pytest.warns(DeprecationWarning, match=f"'unit_mult'.*{NO_EFFECT}"):
        assert bf.unit_mult == 1.0


def test_cmf_unit_mult_warning_names_removal_version():
    with pytest.warns(DeprecationWarning, match=r'will be removed in version 27\.04'):
        ac.BeamformerCMF(unit_mult=2e9)


def test_removed_trait_returns_last_set_value():
    @deprecated_alias({'old': None}, defaults={'old': 1.0})
    class Dummy(HasTraits):
        pass

    obj = Dummy()
    with pytest.warns(DeprecationWarning):
        obj.old = 2.0
    with pytest.warns(DeprecationWarning):
        assert obj.old == 2.0
    with pytest.warns(DeprecationWarning):
        assert Dummy().old == 1.0


def test_removed_trait_read_only_rejects_set():
    @deprecated_alias({'old': None}, read_only=True)
    class Dummy(HasTraits):
        pass

    with pytest.raises(Exception, match='old'):
        Dummy().old = 1.0


def test_renamed_trait_still_aliases_new_trait():
    @deprecated_alias({'old': 'new'})
    class Dummy(HasTraits):
        new = Float(1.0)

    obj = Dummy()
    with pytest.warns(DeprecationWarning, match="'new' trait instead"):
        obj.old = 2.0
    assert obj.new == 2.0
